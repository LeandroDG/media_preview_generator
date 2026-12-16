"""Check one file: read it whole, then play it through, in one visit."""

from __future__ import annotations

import math
import os
from collections.abc import Callable

from ..markers.freeze import Freeze
from ..markers.probe import ProbeError, ffprobe_path_for, probe_media
from .decode import DecodeCancelled, decode_file
from .scan import DAMAGED, READ_ERROR, TRUNCATED, scan_file

NOT_PLAYED, PLAYS, FEW_ERRORS, ERRORS = "", "ok", "few_errors", "errors"
# From this many decoder messages on, the damage is taken for real; fewer can be a quirk of how the file was made.
MANY_ERRORS = 20
# A file whose playback ends this much before its declared length is cut inside its container.
SHORT_SHARE = 0.9
SHORT_MIN_S = 60.0

PHASE_READ = "Reading the file"
PHASE_PLAY = "Checking the video"


def clock(seconds: float) -> str:
    """Seconds as ``h:mm:ss`` or ``m:ss``."""
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"


def _falls_short(seconds: float, duration: float) -> bool:
    return duration - seconds > SHORT_MIN_S and seconds < duration * SHORT_SHARE


def _length(ffmpeg: str, path: str, declared: float, played: float) -> float:
    """The length to judge playback against, 0 when unknown.

    A subtitle track can stretch what the container declares far past the picture and the sound, so a file that seems
    to end early is measured by those.
    """
    if not math.isfinite(declared):
        return 0.0
    if _falls_short(played, declared):
        try:
            measured = probe_media(path, ffprobe=ffprobe_path_for(ffmpeg)).duration_ms
        except ProbeError:
            return declared
        return min(declared, measured / 1000) if measured else declared
    return declared


def classify_video(decoded: dict, duration: float) -> tuple[str, str]:
    """Return ``(state, reason)`` from what decoding the file reported.

    Args:
        decoded: ``decode_file``'s evidence.
        duration: The length the container declares, 0 when unknown.
    """
    errors, seconds = decoded["errors"], decoded["seconds"]
    if seconds <= 0:
        return ERRORS, "nothing in it could be played"
    if errors:
        first, last = clock(decoded["first_error_s"] or 0), clock(decoded["last_error_s"] or 0)
        where = f"near {first}" if first == last else f"between {first} and {last}"
        text = f"{errors:,} decoding {'error' if errors == 1 else 'errors'} {where}"
        return (ERRORS if errors >= MANY_ERRORS else FEW_ERRORS), text
    if decoded["returncode"]:
        return ERRORS, f"playback stops at {clock(seconds)}"
    if _falls_short(seconds, duration):
        return ERRORS, f"playback ends at {clock(seconds)} of {clock(duration)}"
    return PLAYS, ""


def check_file(
    ffmpeg: str,
    path: str,
    *,
    detail: dict | None = None,
    gpu: str | None = None,
    gpu_device_path: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    pause_check: Callable[[], bool] | Freeze | None = None,
    phase_callback: Callable[[str], None] | None = None,
    on_progress: Callable[[float, float, float], None] | None = None,
    nice_level: int = 10,
) -> dict:
    """Read ``path`` unless ``detail`` already holds that result, then decode all of it.

    Args:
        ffmpeg: The FFmpeg to decode with.
        path: The video.
        detail: An earlier ``scan_file`` result of the file as it is now.
        gpu: The worker's GPU type, None on a CPU worker.
        gpu_device_path: ``cuda:<index>`` or a ``/dev/dri`` render node.
        cancel_check: True once the job is cancelled.
        pause_check: True while the work must stop where it is.
        phase_callback: Told each step's name.
        on_progress: ``(percent, done, total)`` of the current step.
        nice_level: FFmpeg's nice increment.

    Returns:
        ``{"detail": scan result, "video": decode result with "state" and "reason"}``.

    Raises:
        DecodeCancelled: The job was cancelled.
        DecodeError: FFmpeg couldn't run; it says nothing about the file.
        FileChanged: The file changed while it was being read.
        OSError: The file couldn't be opened.
    """
    freeze = Freeze.of(pause_check)
    name = os.path.basename(path)

    def report(done: float, total: float) -> None:
        if on_progress and total > 0:
            on_progress(min(100.0, done / total * 100), done, total)

    def tick(done: int, total: int) -> None:
        freeze.hold(cancel_check=cancel_check, name=name)
        if cancel_check and cancel_check():
            raise DecodeCancelled(f"Check of {name} cancelled")
        report(done, total)

    if detail is None:
        if phase_callback:
            phase_callback(PHASE_READ)
        detail = scan_file(path, keep_cached=True, tick=tick)
    if detail["state"] == READ_ERROR:
        # Decoding would spend minutes retrying the same bad places.
        return {"detail": detail, "video": {"state": ERRORS, "reason": "the disk couldn't read all of it"}}
    if phase_callback:
        phase_callback(PHASE_PLAY)
    if gpu == "INTEL" and detail["state"] in (DAMAGED, TRUNCATED):
        # Large gaps hang an Intel GPU's decoder until the kernel resets it.
        gpu = None
    decoded = decode_file(
        ffmpeg,
        path,
        gpu=gpu,
        gpu_device_path=gpu_device_path,
        cancel_check=cancel_check,
        pause_check=freeze,
        on_progress=lambda seconds: report(seconds, detail["duration"]),
        nice_level=nice_level,
    )
    state, reason = classify_video(decoded, _length(ffmpeg, path, detail["duration"], decoded["seconds"]))
    return {"detail": detail, "video": {**decoded, "state": state, "reason": reason}}
