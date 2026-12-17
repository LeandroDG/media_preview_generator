"""Decode a whole video and its audio without keeping any frame, and count what the decoders complain about.

A read of the bytes (``scan``) finds data that never arrived, which a decoder can pass over in silence; only decoding
finds data that is there but wrong. A GPU notices more damage than FFmpeg's own decoders, HEVC above all, but FFmpeg
doesn't pass on what it noticed: ``nvdec`` asks an NVIDIA driver after every frame, and a preloaded library
(``docker/vacheck``) writes down what an Intel driver reports. Apple's decoder refuses a damaged frame, and every frame
after it until the next keyframe, which FFmpeg does report. What none of them can decode goes to the CPU.
"""

from __future__ import annotations

import collections
import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable

from loguru import logger

from ..markers.freeze import Freeze
from ..markers.probe import kill_and_collect
from ..utils import dies_with_caller, niced

POLL_S = 0.5
# No decoded second for this long: the read hangs.
STALL_S = 600.0
KEPT_LINES = 8
VACHECK = "/usr/local/lib/mpg-vacheck.so"
CPU = "cpu"
# What the wrapper that starts FFmpeg ends with when it can't.
NOT_STARTED = (126, 127)
# FFmpeg ended by a signal it caught: the container is stopping.
INTERRUPTED = 255
_SERIOUS = re.compile(r"\[(error|fatal|panic)\]")
# Odd timestamps on the muxer side, an MP4 that names a chapter track it doesn't have, and a GPU that can't take the
# codec, after which FFmpeg decodes on the CPU. Nothing is wrong with the picture or the sound.
_HARMLESS = re.compile(
    r"non.monoton|Application provided invalid|Timestamps are unset|No support for codec|Failed setup for format"
    r"|Referenced QT chapter track not found|hwaccel initiali[sz]ation|does not support (the )?(requested )?(profile|format)",
    re.IGNORECASE,
)
# A progress report that landed between the two halves of a log line.
_PROGRESS = re.compile(r"\] frame=\s*\d+$")
# A GPU driver's own report on a frame.
_DRIVER = re.compile(r"\[(nvdec|vacheck)\] \[error\]|\[error\] hardware accelerator failed to decode picture")
# The share, or a demuxer that calls the end of a cut file by the same name.
_IO = re.compile(r"Input/output error|Stale file handle|Connection timed out|Host is down", re.IGNORECASE)
# The one warning that means a wrong picture: the decoder hid the damage and went on without an error.
_CORRUPT = re.compile(r"corrupt decoded frame|corrupt input packet", re.IGNORECASE)


def is_damage(line: str) -> bool:
    """Whether a line of FFmpeg's log (``-v repeat+level+warning``) says the file's data is wrong."""
    if "[warning]" in line:
        return _CORRUPT.search(line) is not None
    if _PROGRESS.search(line):
        return False
    return _SERIOUS.search(line) is not None and _HARMLESS.search(line) is None


class DecodeError(Exception):
    """The file couldn't be decoded for a reason that says nothing about the file."""


class DecodeCancelled(DecodeError):
    """The job was cancelled."""


class DecodeStalled(DecodeError):
    """FFmpeg stopped advancing; ``seen`` is what it had reported until then."""

    def __init__(self, message: str, seen: dict) -> None:
        super().__init__(message)
        self.seen = seen


class _Watch:
    """What FFmpeg has said so far: how far it got, and the error lines with the second each came at."""

    def __init__(self, on_progress: Callable[[float], None] | None) -> None:
        self.seconds = 0.0
        # The last time reported; a broken timestamp can send ``seconds`` far ahead, where it stays.
        self.at = 0.0
        self.errors = 0
        self.driver_errors = 0
        self.io_errors = 0
        self.first_error_s: float | None = None
        self.last_error_s: float | None = None
        self.lines: list[str] = []
        self.tail: collections.deque[str] = collections.deque(maxlen=KEPT_LINES)
        self._on_progress = on_progress

    def found(self) -> dict:
        """The evidence so far, as ``decode_file`` returns it."""
        return {
            "errors": self.errors,
            "driver_errors": self.driver_errors,
            "io_errors": self.io_errors,
            "first_error_s": self.first_error_s,
            "last_error_s": self.last_error_s,
            "lines": list(self.lines),
            "last_line": self.tail[-1] if self.tail else "",
            "seconds": round(self.seconds, 1),
        }

    def read_progress(self, stream) -> None:
        for raw in iter(stream.readline, b""):
            self._progress(raw.decode("ascii", "replace").strip())

    def _progress(self, line: str) -> None:
        key, _, value = line.partition("=")
        if key == "out_time_us" and value.lstrip("-").isdigit():
            self.at = int(value) / 1e6
            self.seconds = max(self.seconds, self.at)
            if self._on_progress:
                self._on_progress(self.seconds)

    def read_errors(self, stream) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("out_time_us="):  # the GPU helper's FFmpeg has no other way out
                self._progress(line)
                continue
            if not is_damage(line):
                continue
            self.errors += 1
            self.driver_errors += _DRIVER.search(line) is not None
            self.io_errors += _IO.search(line) is not None
            self.last_error_s = self.seconds
            if self.first_error_s is None:
                self.first_error_s = self.seconds
            if len(self.lines) < KEPT_LINES:
                self.lines.append(line[:300])
            self.tail.append(line[:300])


def cpu_threads() -> int:
    """How many threads a decode on the CPU gets: a third of the cores, so a small server stays usable meanwhile.

    4K AV1 always decodes there: NVIDIA decodes damaged AV1 without a word, so a GPU would pass a broken file.
    """
    return min(8, max(2, (os.cpu_count() or 2) // 3))


def command(ffmpeg: str, path: str, hwaccel: tuple[str, ...] = ()) -> list[str]:
    """The FFmpeg command: the first real video track and every audio track, decoded and thrown away.

    Args:
        ffmpeg: The FFmpeg to run.
        path: The video.
        hwaccel: The FFmpeg options that decode on a GPU and leave the frames there; none decodes on the CPU.
    """
    return [
        *(
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "repeat+level+warning",
            "-progress",
            "pipe:1",
            "-stats_period",
            "1",
        ),
        *(hwaccel or ("-threads", str(cpu_threads()))),
        *("-err_detect:a", "crccheck"),
        *("-i", path, "-map", "0:V:0?", "-map", "0:a?", "-fps_mode", "passthrough", "-f", "null", "-"),
    ]


def gpu_command(ffmpeg: str, path: str, gpu: str | None, device: str | None) -> tuple[list[str], dict | None] | None:
    """The command and environment that check ``path`` on this GPU, or None when only the CPU can."""
    if gpu == "NVIDIA":
        index = (device or "").partition("cuda:")[2] or "0"
        return [sys.executable, "-I", os.path.join(os.path.dirname(__file__), "nvdec.py"), ffmpeg, path, index], None
    if gpu == "INTEL" and device and device.startswith("/dev/dri/") and os.path.exists(VACHECK):
        hwaccel = ("-hwaccel", "vaapi", "-hwaccel_device", device, "-hwaccel_output_format", "vaapi")
        return command(ffmpeg, path, hwaccel), {**os.environ, "LD_PRELOAD": VACHECK}
    if gpu == "APPLE":
        return command(ffmpeg, path, ("-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld")), None
    return None


def _run(
    args: list[str],
    env: dict | None,
    path: str,
    freeze: Freeze,
    cancel_check: Callable[[], bool] | None,
    on_progress: Callable[[float], None] | None,
    nice_level: int,
) -> dict:
    name = os.path.basename(path)
    freeze.hold(cancel_check=cancel_check, name=name)
    if cancel_check and cancel_check():
        raise DecodeCancelled(f"Check of {name} cancelled")
    args, preexec = dies_with_caller(niced(args, nice_level))
    try:
        proc = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, preexec_fn=preexec, env=env
        )
    except OSError as exc:
        raise DecodeError(f"Couldn't start FFmpeg for {name}: {exc.strerror or exc}") from exc
    watch = _Watch(on_progress)
    readers = [
        threading.Thread(target=watch.read_progress, args=(proc.stdout,), daemon=True, name="integrity-progress"),
        threading.Thread(target=watch.read_errors, args=(proc.stderr,), daemon=True, name="integrity-errors"),
    ]
    for reader in readers:
        reader.start()
    moved_at, reached = freeze.clock(), (-1.0, 0)
    try:
        while True:
            try:
                proc.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                freeze.hold(proc, cancel_check=cancel_check, name=name)
                if cancel_check and cancel_check():
                    raise DecodeCancelled(f"Check of {name} cancelled") from None
                now = (watch.at, watch.errors)
                if now != reached:
                    moved_at, reached = freeze.clock(), now
                elif freeze.clock() - moved_at > STALL_S:
                    raise DecodeStalled(f"FFmpeg stopped making progress on {name}", watch.found()) from None
    except BaseException:
        if os.name == "posix":
            # The GPU helper has an FFmpeg of its own, in the same session.
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
        kill_and_collect(proc, what=f"file check of {name}", reaper_name="integrity-reaper", wait_s=5.0)
        raise
    for reader in readers:
        reader.join(10)
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()
    if cancel_check and cancel_check():
        raise DecodeCancelled(f"Check of {name} cancelled")
    return {"returncode": proc.returncode, **watch.found()}


def _still_readable(path: str) -> None:
    """Raise DecodeError when the share is what failed; a file that reads fine is itself cut."""
    try:
        with open(path, "rb") as handle:
            handle.read(1 << 20)
            handle.seek(max(0, os.fstat(handle.fileno()).st_size - (1 << 20)))
            handle.read()
    except OSError as exc:
        raise DecodeError(f"Couldn't read {os.path.basename(path)}: {exc.strerror or exc}") from exc


def decode_file(
    ffmpeg: str,
    path: str,
    *,
    gpu: str | None = None,
    gpu_device_path: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    pause_check: Callable[[], bool] | Freeze | None = None,
    on_progress: Callable[[float], None] | None = None,
    nice_level: int = 10,
) -> dict:
    """Decode ``path`` from start to end.

    Args:
        ffmpeg: The FFmpeg to decode with.
        path: The video.
        gpu: The worker's GPU type, None on a CPU worker.
        gpu_device_path: ``cuda:<index>`` or a ``/dev/dri`` render node.
        cancel_check: True once the job is cancelled.
        pause_check: True while the decode must stop where it is.
        on_progress: Told the second of the video reached.
        nice_level: The decode's nice increment.

    Returns:
        ``errors`` (how many the decoders reported), ``first_error_s``/``last_error_s``, ``lines`` (the first few),
        ``last_line``, ``seconds`` decoded, ``returncode`` and ``device`` (``nvidia``, ``intel``, ``apple`` or
        ``cpu``).

    Raises:
        DecodeCancelled: The job was cancelled.
        DecodeError: FFmpeg couldn't start, was stopped, or hung, or the share failed.
    """
    freeze = Freeze.of(pause_check)
    name = os.path.basename(path)
    seen: dict = {"errors": 0, "driver_errors": 0}
    on_gpu = gpu_command(ffmpeg, path, gpu, gpu_device_path)
    if on_gpu is not None:
        try:
            seen = _run(*on_gpu, path, freeze, cancel_check, on_progress, nice_level)
            if seen["returncode"] == 0 and not seen["io_errors"]:
                return {**seen, "device": str(gpu).lower()}
            logger.debug("File check of {} goes to the CPU: the GPU ended with {}", path, seen["returncode"])
        except DecodeStalled as exc:
            seen = exc.seen
            logger.debug("File check of {} goes to the CPU: the GPU stopped", path)
    for _attempt in range(2):
        result = _run(command(ffmpeg, path), None, path, freeze, cancel_check, on_progress, nice_level)
        result["device"] = CPU
        if not result["io_errors"]:
            break
        _still_readable(path)
    if result["returncode"] < 0 or result["returncode"] in (137, INTERRUPTED):
        raise DecodeError(f"FFmpeg was stopped while checking {name}")
    if result["returncode"] in NOT_STARTED and not result["seconds"]:
        raise DecodeError(f"Couldn't start FFmpeg for {name}: {result['last_line'] or ffmpeg}")
    # Apple's decoder refuses every frame of a video it can't play at all.
    reported = seen["driver_errors"] if gpu != "APPLE" or seen.get("seconds") else 0
    if reported > result["errors"]:
        # What the GPU had already reported stands: the CPU passes over some of it in silence. Without a report on a
        # frame, the GPU only failed to start.
        found = ("errors", "driver_errors", "first_error_s", "last_error_s", "lines", "last_line")
        result.update({key: seen[key] for key in found})
    return result
