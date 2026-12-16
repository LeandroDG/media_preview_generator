"""Decode a whole video and its audio without keeping any frame, and count what the decoders complain about.

A read of the bytes (``scan``) finds data that never arrived, which a decoder can pass over in silence; only decoding
finds data that is there but wrong. A GPU notices more damage than FFmpeg's own decoders, HEVC above all, but FFmpeg
doesn't pass on what it noticed: ``nvdec`` asks an NVIDIA driver after every frame, and a preloaded library
(``docker/vacheck``) writes down what an Intel driver reports. What neither can decode goes to the CPU.
"""

from __future__ import annotations

import collections
import os
import re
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
# What the muxer side says about odd timestamps; nothing is wrong with the picture or the sound.
_HARMLESS = re.compile(r"non.monoton|Application provided invalid|Timestamps are unset", re.IGNORECASE)
# The one warning that means a wrong picture: the decoder hid the damage and went on without an error.
_CORRUPT = re.compile(r"corrupt decoded frame|corrupt input packet", re.IGNORECASE)


def is_damage(line: str) -> bool:
    """Whether a line of FFmpeg's log (``-v repeat+level+warning``) says the file's data is wrong."""
    if "[warning]" in line:
        return _CORRUPT.search(line) is not None
    return _HARMLESS.search(line) is None


class DecodeError(Exception):
    """The file couldn't be decoded for a reason that says nothing about the file."""


class DecodeCancelled(DecodeError):
    """The job was cancelled."""


class _Watch:
    """What FFmpeg has said so far: how far it got, and the error lines with the second each came at."""

    def __init__(self, on_progress: Callable[[float], None] | None) -> None:
        self.seconds = 0.0
        self.errors = 0
        self.first_error_s: float | None = None
        self.last_error_s: float | None = None
        self.lines: list[str] = []
        self.tail: collections.deque[str] = collections.deque(maxlen=KEPT_LINES)
        self._on_progress = on_progress

    def read_progress(self, stream) -> None:
        for raw in iter(stream.readline, b""):
            key, _, value = raw.decode("ascii", "replace").strip().partition("=")
            if key == "out_time_us" and value.lstrip("-").isdigit():
                self.seconds = max(self.seconds, int(value) / 1e6)
                if self._on_progress:
                    self._on_progress(self.seconds)

    def read_errors(self, stream) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if not line or not is_damage(line):
                continue
            self.errors += 1
            self.last_error_s = self.seconds
            if self.first_error_s is None:
                self.first_error_s = self.seconds
            if len(self.lines) < KEPT_LINES:
                self.lines.append(line[:300])
            self.tail.append(line[:300])


def command(ffmpeg: str, path: str, device: str | None = None) -> list[str]:
    """The FFmpeg command: the first real video track and every audio track, decoded and thrown away.

    Args:
        ffmpeg: The FFmpeg to run.
        path: The video.
        device: The Intel GPU's render node; None decodes on the CPU. Frames come back to memory, since the driver
            reports on a frame only when it is fetched.
    """
    hw = ("-hwaccel", "vaapi", "-hwaccel_device", device) if device else ()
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
        *hw,
        *("-err_detect:a", "crccheck"),
        *("-i", path, "-map", "0:V:0?", "-map", "0:a?", "-fps_mode", "passthrough", "-f", "null", "-"),
    ]


def gpu_command(ffmpeg: str, path: str, gpu: str | None, device: str | None) -> tuple[list[str], dict | None] | None:
    """The command and environment that check ``path`` on this GPU, or None when only the CPU can."""
    if gpu == "NVIDIA":
        index = (device or "").partition("cuda:")[2] or "0"
        return [sys.executable, "-I", os.path.join(os.path.dirname(__file__), "nvdec.py"), ffmpeg, path, index], None
    if gpu == "INTEL" and device and device.startswith("/dev/dri/") and os.path.exists(VACHECK):
        return command(ffmpeg, path, device), {**os.environ, "LD_PRELOAD": VACHECK}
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
                now = (watch.seconds, watch.errors)
                if now != reached:
                    moved_at, reached = freeze.clock(), now
                elif freeze.clock() - moved_at > STALL_S:
                    raise DecodeError(f"FFmpeg stopped making progress on {name}") from None
    except BaseException:
        kill_and_collect(proc, what=f"file check of {name}", reaper_name="integrity-reaper", wait_s=5.0)
        raise
    for reader in readers:
        reader.join(10)
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()
    return {
        "returncode": proc.returncode,
        "errors": watch.errors,
        "first_error_s": watch.first_error_s,
        "last_error_s": watch.last_error_s,
        "lines": watch.lines,
        "last_line": watch.tail[-1] if watch.tail else "",
        "seconds": round(watch.seconds, 1),
    }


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
        ``last_line``, ``seconds`` decoded, ``returncode`` and ``device`` (``nvidia``, ``intel`` or ``cpu``).

    Raises:
        DecodeCancelled: The job was cancelled.
        DecodeError: FFmpeg couldn't start, was killed, or hung.
    """
    freeze = Freeze.of(pause_check)
    seen: dict = {"errors": 0}
    on_gpu = gpu_command(ffmpeg, path, gpu, gpu_device_path)
    if on_gpu is not None:
        seen = {**_run(*on_gpu, path, freeze, cancel_check, on_progress, nice_level), "device": str(gpu).lower()}
        if seen["returncode"] == 0:
            return seen
        logger.debug("File check of {} goes to the CPU: the GPU ended with {}", path, seen["returncode"])
    result = {**_run(command(ffmpeg, path), None, path, freeze, cancel_check, on_progress, nice_level), "device": CPU}
    if result["returncode"] < 0 or result["returncode"] == 137:
        raise DecodeError(f"FFmpeg was killed while checking {os.path.basename(path)}")
    if result["returncode"] in NOT_STARTED and not result["seconds"]:
        raise DecodeError(f"Couldn't start FFmpeg for {os.path.basename(path)}: {result['last_line'] or ffmpeg}")
    if seen["errors"] > result["errors"]:
        # What the GPU had already reported stands: the CPU passes over some of it in silence.
        found = ("errors", "first_error_s", "last_error_s", "lines", "last_line")
        result.update({key: seen[key] for key in found})
    return result
