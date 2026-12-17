# ruff: noqa: F811
"""File checks: decoding, the verdict, the stored results, the job's stages, the API and the node step."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from media_preview_generator.config.read_limits import ReadLimit, full_folders, parse_read_limits, validate_read_limits
from media_preview_generator.integrity import check as check_module
from media_preview_generator.integrity import decode, job, nvdec
from media_preview_generator.integrity.check import ERRORS, FEW_ERRORS, PLAYS, check_file, classify_video
from media_preview_generator.integrity.scan import DAMAGED, OK, READ_ERROR, SUSPECT, TRUNCATED, FileChanged, scan_file
from media_preview_generator.integrity.store import IntegrityStore
from media_preview_generator.job_kinds import CPU_ONLY_KINDS, JOB_KIND_INTEGRITY, JOB_KIND_PREVIEWS
from media_preview_generator.nodes import protocol, remote_ops
from media_preview_generator.nodes.executor import NodeTaskError
from media_preview_generator.nodes.server import ops
from media_preview_generator.processing.types import ProcessableItem
from tests.markers.conftest import api_headers, app, client  # noqa: F401 - fixtures


def _decoded(**over) -> dict:
    return {
        "errors": 0,
        "driver_errors": 0,
        "io_errors": 0,
        "first_error_s": None,
        "last_error_s": None,
        "lines": [],
        "last_line": "",
        "seconds": 2400.0,
        "returncode": 0,
        **over,
    }


def _detail(path, state=OK, **over) -> dict:
    info = os.stat(path)
    return {
        "state": state,
        "reason": "" if state == OK else "why",
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "duration": 2400.0,
        "runs": [],
        "errors": [],
        **over,
    }


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "Film.mkv"
    path.write_bytes(os.urandom(4096))
    return str(path)


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "config").mkdir()
    monkeypatch.setattr(job, "write_line", lambda *args, **kwargs: None)
    return tmp_path / "config"


# --- decoding ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "damage"),
    [
        ("[dec:h264 @ 0x1] [warning] corrupt decoded frame", True),
        ("[h264 @ 0x1] [error] error while decoding MB 1 2, bytestream 3", True),
        ("[hevc @ 0x1] [error] Could not find ref with POC 3", True),
        ("[matroska,webm @ 0x1] [warning] Could not find codec parameters for stream 4", False),
        ("[null @ 0x1] [error] Application provided invalid, non monotonically increasing dts to muxer", False),
        ("[nvdec] [error] damaged frame 12", True),
        ("[nvdec] [info] av1", False),
        ("[in#0 @ 0x56] [error] Referenced QT chapter track not found", False),
        ("[vacheck] the driver failed: 0x1", False),
        ("[null @ 0x1] [error] frame=  123", False),
        ("  File nvdec.py, line 3, in main", False),
        ("[hevc @ 0x1] [error] hardware accelerator failed to decode picture", True),
        ("[hevc @ 0x1] [warning] vt decoder cb: output image buffer is null: -17694, reconfig 0", False),
        ("[mpeg4 @ 0x1] [error] No support for codec mpeg4 profile 15.", False),
        ("[mpeg4 @ 0x1] [error] Failed setup for format vaapi: hwaccel initialisation returned error.", False),
    ],
)
def test_which_log_lines_mean_damage(line, damage):
    assert decode.is_damage(line) is damage


@pytest.mark.parametrize(("cores", "threads"), [(None, 2), (4, 2), (12, 4), (32, 8)])
def test_a_cpu_decode_leaves_cores_to_the_rest(monkeypatch, cores, threads):
    monkeypatch.setattr(decode.os, "cpu_count", lambda: cores)
    args = decode.command("ffmpeg", "/film.mkv")
    assert args[args.index("-threads") + 1] == str(threads)
    assert args.index("-threads") < args.index("-i")
    assert "-threads" not in decode.command("ffmpeg", "/film.mkv", ("-hwaccel", "vaapi"))


def test_a_cpu_decode_hides_no_repeated_line():
    args = decode.command("/ffmpeg", "/media/Film.mkv")

    assert args[0] == "/ffmpeg"
    assert args[args.index("-i") + 1] == "/media/Film.mkv"
    assert args[args.index("-v") + 1] == "repeat+level+warning"
    assert "-hwaccel" not in args


def _fake_ffmpeg(monkeypatch, script: str) -> None:
    monkeypatch.setattr(decode, "command", lambda *args: [sys.executable, "-c", script])
    monkeypatch.setattr(decode, "niced", lambda args, *rest, **kwargs: args)
    monkeypatch.setattr(decode, "POLL_S", 0.02)


def test_decode_counts_the_errors_and_when_they_came(monkeypatch):
    _fake_ffmpeg(
        monkeypatch,
        "import sys,time\n"
        "print('out_time_us=61000000', flush=True); time.sleep(0.3)\n"
        "print('[h264 @ 0x1] [error] bad', file=sys.stderr, flush=True)\n"
        "print('[mkv @ 0x1] [warning] odd', file=sys.stderr, flush=True); time.sleep(0.3)\n"
        "print('out_time_us=125000000', flush=True)\n",
    )
    result = decode.decode_file("/ffmpeg", "/media/Film.mkv")

    assert (result["errors"], result["first_error_s"], result["last_error_s"]) == (1, 61.0, 61.0)
    assert (result["seconds"], result["returncode"]) == (125.0, 0)


def test_a_cancelled_decode_stops(monkeypatch):
    _fake_ffmpeg(monkeypatch, "import time; time.sleep(30)")

    with pytest.raises(decode.DecodeCancelled):
        decode.decode_file("/ffmpeg", "/media/Film.mkv", cancel_check=lambda: True)


@pytest.mark.parametrize(
    ("gpu", "device", "lib", "kind"),
    [
        ("NVIDIA", "cuda:1", False, "nvdec"),
        ("INTEL", "/dev/dri/renderD128", True, "vaapi"),
        ("INTEL", "/dev/dri/renderD128", False, None),
        ("AMD", "/dev/dri/renderD128", True, None),
        ("APPLE", "videotoolbox", False, "videotoolbox"),
        (None, None, True, None),
    ],
)
def test_which_gpus_can_check_a_file(tmp_path, monkeypatch, gpu, device, lib, kind):
    library = tmp_path / "vacheck.so"
    if lib:
        library.touch()
    monkeypatch.setattr(decode, "VACHECK", str(library))
    found = decode.gpu_command("/ffmpeg", "/m/Film.mkv", gpu, device)

    if kind is None:
        assert found is None
    elif kind == "nvdec":
        assert found[0][-3:] == ["/ffmpeg", "/m/Film.mkv", "1"]
        assert found[1] is None
    elif kind == "videotoolbox":
        assert found[0][found[0].index("-hwaccel") + 1] == "videotoolbox"
        assert found[0][found[0].index("-hwaccel_output_format") + 1] == "videotoolbox_vld"
        assert found[1] is None
    else:
        assert found[0][found[0].index("-hwaccel_device") + 1] == device
        # Frames that came back to memory would keep a CPU core busy copying them.
        assert found[0][found[0].index("-hwaccel_output_format") + 1] == "vaapi"
        assert found[1]["LD_PRELOAD"] == str(library)


def _runs(monkeypatch, *results) -> list[list[str]]:
    started: list[list[str]] = []
    left = list(results)
    monkeypatch.setattr(decode, "_run", lambda args, *rest: started.append(args) or dict(left.pop(0)))
    monkeypatch.setattr(decode, "gpu_command", lambda *args: (["gpu"], None) if args[2] else None)
    return started


def test_a_finished_gpu_decode_is_the_result(monkeypatch):
    started = _runs(monkeypatch, _decoded(errors=3))
    result = decode.decode_file("/ffmpeg", "/m/Film.mkv", gpu="NVIDIA", gpu_device_path="cuda:0")

    assert (result["errors"], result["device"], len(started)) == (3, "nvidia", 1)


@pytest.mark.parametrize(
    ("on_gpu", "by_driver", "on_cpu", "errors"),
    [(5, 5, 2, 5), (1, 1, 400, 400), (4, 0, 0, 0)],
    ids=["the driver saw more", "the CPU saw more", "the GPU only failed to start"],
)
def test_a_gpu_that_gives_up_leaves_the_file_to_the_cpu(monkeypatch, on_gpu, by_driver, on_cpu, errors):
    _runs(monkeypatch, _decoded(errors=on_gpu, driver_errors=by_driver, returncode=3), _decoded(errors=on_cpu))
    result = decode.decode_file("/ffmpeg", "/m/Film.mkv", gpu="INTEL", gpu_device_path="/dev/dri/renderD128")

    assert (result["errors"], result["returncode"], result["device"]) == (errors, 0, "cpu")


@pytest.mark.parametrize(("seconds", "errors"), [(900.0, 300), (0.0, 0)])
def test_an_apple_gpu_that_plays_nothing_of_a_file_says_nothing_about_it(monkeypatch, seconds, errors):
    gave_up = _decoded(errors=300, driver_errors=300, returncode=69, seconds=seconds)
    _runs(monkeypatch, gave_up, _decoded())

    assert decode.decode_file("/ffmpeg", "/m/Film.mkv", gpu="APPLE", gpu_device_path="videotoolbox")["errors"] == errors


@pytest.mark.parametrize("seen", [0, 7])
def test_a_gpu_that_hangs_leaves_the_file_to_the_cpu(monkeypatch, seen):
    def run(args, *rest):
        if args == ["gpu"]:
            raise decode.DecodeStalled("stopped", _decoded(errors=seen, driver_errors=seen))
        return _decoded()

    _runs(monkeypatch)
    monkeypatch.setattr(decode, "_run", run)

    result = decode.decode_file("/ffmpeg", "/m/Film.mkv", gpu="INTEL", gpu_device_path="/dev/dri/x")

    assert (result["device"], result["errors"]) == ("cpu", seen)


def test_ffmpeg_stopped_with_the_container_is_not_blamed_on_the_file(monkeypatch):
    _runs(monkeypatch, _decoded(returncode=255))

    with pytest.raises(decode.DecodeError):
        decode.decode_file("/ffmpeg", "/m/Film.mkv")


def test_a_share_that_drops_for_a_moment_is_not_damage(monkeypatch, video):
    _runs(monkeypatch, _decoded(errors=1, io_errors=1), _decoded())

    assert decode.decode_file("/ffmpeg", video)["errors"] == 0


def test_a_share_that_stays_down_is_not_damage(monkeypatch, tmp_path):
    _runs(monkeypatch, _decoded(errors=1, io_errors=1))

    with pytest.raises(decode.DecodeError):
        decode.decode_file("/ffmpeg", str(tmp_path / "gone.mkv"))


def test_the_gpu_helper_reports_its_time_on_stderr(monkeypatch):
    _fake_ffmpeg(monkeypatch, "import sys; print('out_time_us=90000000', file=sys.stderr)")

    result = decode.decode_file("/ffmpeg", "/media/Film.mkv")

    assert (result["seconds"], result["errors"]) == (90.0, 0)


def test_the_codec_is_the_first_real_video_track():
    listing = (
        "  Stream #0:0: Video: mjpeg (Baseline), yuvj420p, 600x900 (attached pic)\n"
        "  Stream #0:1(eng): Audio: aac\n"
        "  Stream #0:2[0x1](und): Video: hevc (Main 10), yuv420p10le\n"
    )

    assert nvdec.video_codec(listing) == "hevc"
    assert nvdec.video_codec("  Stream #0:0: Audio: aac\n") == ""


def test_a_decode_that_stops_advancing_is_not_blamed_on_the_file(monkeypatch):
    _fake_ffmpeg(monkeypatch, "import time; time.sleep(30)")
    monkeypatch.setattr(decode, "STALL_S", 0.1)

    with pytest.raises(decode.DecodeError):
        decode.decode_file("/ffmpeg", "/media/Film.mkv")


def test_a_missing_ffmpeg_is_a_decode_error(monkeypatch):
    monkeypatch.setattr(decode, "command", lambda *args: ["/no/such/ffmpeg"])
    monkeypatch.setattr(decode, "niced", lambda args, *rest, **kwargs: args)

    with pytest.raises(decode.DecodeError):
        decode.decode_file("/no/such/ffmpeg", "/media/Film.mkv")


# --- the verdict ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decoded", "expected"),
    [
        (_decoded(), (PLAYS, "")),
        (_decoded(errors=1, first_error_s=61.0, last_error_s=61.0), (FEW_ERRORS, "1 decoding error near 1:01")),
        (
            _decoded(errors=1200, first_error_s=61.0, last_error_s=3700.0),
            (ERRORS, "1,200 decoding errors between 1:01 and 1:01:40"),
        ),
        (_decoded(returncode=1, seconds=600.0), (ERRORS, "playback stops at 10:00")),
        (_decoded(seconds=1200.0), (ERRORS, "playback ends at 20:00 of 40:00")),
        (_decoded(seconds=2390.0), (PLAYS, "")),
        (_decoded(seconds=0.0), (ERRORS, "nothing in it could be played")),
    ],
)
def test_classify_video(decoded, expected):
    assert classify_video(decoded, 2400.0) == expected


def test_an_unknown_length_is_not_a_short_video():
    assert classify_video(_decoded(seconds=30.0), 0.0) == (PLAYS, "")


# --- one visit --------------------------------------------------------------------------------------------------------


def test_a_file_is_read_then_decoded_in_one_visit(video, monkeypatch):
    calls = []
    monkeypatch.setattr(
        check_module, "scan_file", lambda path, **kw: calls.append(("read", kw["keep_cached"])) or _detail(path)
    )
    monkeypatch.setattr(
        check_module,
        "decode_file",
        lambda ffmpeg, path, **kw: calls.append(("play", ffmpeg, path, kw["nice_level"])) or _decoded(),
    )
    phases: list[str] = []
    result = check_file("/ffmpeg", video, phase_callback=phases.append)

    assert calls == [("read", True), ("play", "/ffmpeg", video, 10)]
    assert phases == [check_module.PHASE_READ, check_module.PHASE_PLAY]
    assert (result["detail"]["state"], result["video"]["state"]) == (OK, PLAYS)


@pytest.mark.parametrize(
    ("measured_ms", "state"),
    [(2_400_000, PLAYS), (7_200_000, ERRORS), (None, ERRORS)],
    ids=["subtitles", "cut", "unknown"],
)
def test_a_length_stretched_by_subtitles_is_not_a_cut(video, monkeypatch, measured_ms, state):
    monkeypatch.setattr(check_module, "decode_file", lambda *a, **kw: _decoded(seconds=2399.0))
    monkeypatch.setattr(check_module, "probe_media", lambda *a, **kw: SimpleNamespace(duration_ms=measured_ms))

    result = check_module.check_file("/ffmpeg", video, detail={**_detail(video), "duration": 7200.0})

    assert result["video"]["state"] == state


def test_a_file_already_read_is_only_decoded(video, monkeypatch):
    monkeypatch.setattr(check_module, "scan_file", lambda *a, **kw: pytest.fail("read again"))
    monkeypatch.setattr(check_module, "decode_file", lambda *a, **kw: _decoded())
    detail = _detail(video)

    assert check_file("/ffmpeg", video, detail=detail)["detail"] is detail


def test_an_unreadable_file_is_not_decoded(video, monkeypatch):
    monkeypatch.setattr(check_module, "scan_file", lambda path, **kw: _detail(path, READ_ERROR))
    monkeypatch.setattr(check_module, "decode_file", lambda *a, **kw: pytest.fail("decoded"))

    assert check_file("/ffmpeg", video)["video"]["state"] == ERRORS


def test_cancelling_stops_the_read(video, monkeypatch):
    monkeypatch.setattr(check_module, "decode_file", lambda *a, **kw: pytest.fail("decoded"))

    with pytest.raises(decode.DecodeCancelled):
        check_file("/ffmpeg", video, cancel_check=lambda: True)


def test_the_read_reports_how_far_it_is(video):
    seen: list[tuple[int, int]] = []
    scan_file(video, tick=lambda done, size: seen.append((done, size)))

    assert seen[-1] == (4096, 4096)


# --- the store --------------------------------------------------------------------------------------------------------


# --- speed and time left ----------------------------------------------------------------------------------------------


def _pace():
    clock = SimpleNamespace(now=0.0)
    return job._Pace(lambda: clock.now), clock


def test_each_step_has_its_own_speed_and_time_left():
    pace, clock = _pace()
    pace.step(check_module.PHASE_READ)
    assert pace.at(0, 1e9) == ("0.0x", 0.0)
    clock.now = 4
    assert pace.at(400e6, 1e9) == ("100 MB/s", 6.0)
    pace.step(check_module.PHASE_PLAY)
    assert pace.at(0, 3600) == ("0.0x", 0.0)
    clock.now = 14
    assert pace.at(80, 3600) == ("8.0x", 440.0)


def test_the_speed_is_the_recent_one():
    pace, clock = _pace()
    for second in range(0, 61, 2):
        clock.now = second
        speed, _left = pace.at(second * 10 if second <= 30 else 300 + (second - 30) * 2, 3600)
    assert speed == "2.0x"


def test_a_pause_does_not_slow_the_speed():
    pace, clock = _pace()
    pace.at(0, 3600)
    clock.now = 5
    pace.at(50, 3600)
    clock.now = 605
    assert pace.at(50, 3600) == ("0.0x", 0.0)
    clock.now = 610
    assert pace.at(100, 3600) == ("10.0x", 350.0)


def test_the_worker_is_told_the_speed_and_time_left(video, config_dir, monkeypatch):
    clock = iter(range(0, 1000, 5))
    pace = job._Pace(lambda: float(next(clock)))
    monkeypatch.setattr(job, "_Pace", lambda: pace)
    phases: list[str] = []
    seen: list[tuple] = []

    def check(ffmpeg, path, *, phase_callback, on_progress, **kwargs):
        phase_callback(check_module.PHASE_PLAY)
        on_progress(0.0, 0.0, 2400.0)
        on_progress(5.0, 120.0, 2400.0)
        return {"detail": _detail(path), "video": {**_decoded(), "state": PLAYS, "reason": ""}}

    monkeypatch.setattr(job, "check_file", check)
    job.process_item(
        ProcessableItem(canonical_path=video, server_id="plex"),
        ctx=SimpleNamespace(ffmpeg="/ffmpeg", again=True, freeze_check=None),
        phase_callback=phases.append,
        progress_callback=lambda *args: seen.append(args),
    )
    assert phases == [check_module.PHASE_PLAY]
    assert seen[-1] == (5.0, 120.0, 2400.0, "24.0x", 95.0)


def test_the_store_keeps_both_results_apart(video, tmp_path):
    detail = _detail(video)
    with IntegrityStore(str(tmp_path / "i.db")) as store:
        store.save(video, detail)
        assert store.get(video, detail["size"], detail["mtime_ns"]) == (detail, None)
        store.save(video, detail, {"state": PLAYS, "reason": ""})
        assert store.get(video, detail["size"], detail["mtime_ns"]) == (detail, {"state": PLAYS, "reason": ""})
        assert store.get(video, detail["size"] + 1, detail["mtime_ns"]) == (None, None)


def test_the_page_filters_and_counts(video, tmp_path):
    rows = {
        "/m/ok.mkv": (OK, PLAYS),
        "/m/holes.mkv": (DAMAGED, None),
        "/m/glitch.mkv": (OK, FEW_ERRORS),
        "/m/broken 100%.mkv": (OK, ERRORS),
        "/m/maybe.mkv": (SUSPECT, None),
        "/m/both.mkv": (SUSPECT, ERRORS),
    }
    with IntegrityStore(str(tmp_path / "i.db")) as store:
        for path, (state, played) in rows.items():
            store.save(path, _detail(video, state), {"state": played, "reason": ""} if played else None)
        names = lambda show, q="": {row["path"] for row in store.page(show, q, 0, 100)[1]}  # noqa: E731
        assert names("problems") == {"/m/holes.mkv", "/m/broken 100%.mkv", "/m/both.mkv"}
        assert names("suspect") == {"/m/glitch.mkv", "/m/maybe.mkv"}
        assert names("all") == set(rows)
        assert names("all", "BROKEN 100%") == {"/m/broken 100%.mkv"}
        assert names("all", "_") == set()
        assert store.summary() == {"files": 6, "played": 4, "problems": 3, "suspect": 2}
        total, page = store.page("all", "", 4, 100)
        assert (total, len(page)) == (6, 2)


# --- the job's stages -------------------------------------------------------------------------------------------------


def _item(path: str) -> ProcessableItem:
    return ProcessableItem(canonical_path=path, server_id="", title="Film")


def _save(video: str, detail: dict, played: dict | None) -> None:
    with IntegrityStore(job.db_path()) as store:
        store.save(video, detail, played)


@pytest.mark.parametrize(
    ("state", "played", "again", "key"),
    [
        (OK, PLAYS, False, job.UP_TO_DATE),
        (DAMAGED, PLAYS, False, job.PROBLEMS),
        (TRUNCATED, ERRORS, False, job.PROBLEMS),
        (SUSPECT, PLAYS, False, job.SUSPECT_KEY),
        (OK, FEW_ERRORS, False, job.SUSPECT_KEY),
        (OK, None, False, None),
        (READ_ERROR, ERRORS, False, None),
        (OK, PLAYS, True, None),
    ],
)
def test_the_check_stage_settles_only_what_is_done(config_dir, video, state, played, again, key):
    _save(video, _detail(video, state), {"state": played, "reason": ""} if played else None)
    outcome = job.check_item(_item(video), ctx=job.IntegrityContext("/ffmpeg", again=again))

    assert (outcome.outcome_key if outcome else None) == key


def test_a_file_that_is_gone_is_settled(config_dir, tmp_path):
    outcome = job.check_item(_item(str(tmp_path / "gone.mkv")), ctx=job.IntegrityContext("/ffmpeg"))

    assert outcome.outcome_key == job.FILE_NOT_FOUND


@pytest.mark.parametrize("again", [False, True])
def test_the_worker_reuses_the_read_unless_told_to_check_again(config_dir, video, monkeypatch, again):
    earlier = _detail(video)
    _save(video, earlier, None)
    seen = {}

    def fake(ffmpeg, path, **kwargs):
        seen.update(kwargs, ffmpeg=ffmpeg, path=path)
        return {"detail": _detail(path), "video": {"state": PLAYS, "reason": ""}}

    monkeypatch.setattr(job, "check_file", fake)
    outcome = job.process_item(_item(video), ctx=job.IntegrityContext("/ffmpeg", again=again))

    assert outcome.outcome_key == job.OK_KEY
    assert (seen["ffmpeg"], seen["path"]) == ("/ffmpeg", video)
    assert seen["detail"] == (None if again else earlier)
    assert job._saved(video)[1] == {"state": PLAYS, "reason": ""}


@pytest.mark.parametrize(
    ("error", "key"),
    [
        (FileChanged("x"), job.CHANGED),
        (decode.DecodeError("FFmpeg was killed"), job.FAILED),
        (OSError(5, "Input/output error"), job.FAILED),
    ],
)
def test_a_check_that_could_not_finish_saves_nothing(config_dir, video, monkeypatch, error, key):
    def fake(*args, **kwargs):
        raise error

    monkeypatch.setattr(job, "check_file", fake)
    outcome = job.process_item(_item(video), ctx=job.IntegrityContext("/ffmpeg"))

    assert outcome.outcome_key == key
    assert job._saved(video) == (None, None)


def test_a_file_replaced_while_it_was_decoded_saves_nothing(config_dir, video, monkeypatch):
    def fake(ffmpeg, path, **kwargs):
        detail = _detail(path)
        with open(path, "ab") as handle:
            handle.write(b"more")
        return {"detail": detail, "video": {"state": PLAYS, "reason": ""}}

    monkeypatch.setattr(job, "check_file", fake)

    assert job.process_item(_item(video), ctx=job.IntegrityContext("/ffmpeg")).outcome_key == job.CHANGED
    assert job._saved(video) == (None, None)


def test_a_node_that_rounds_the_files_time_still_counts(config_dir, video, monkeypatch):
    def fake(ffmpeg, path, **kwargs):
        detail = _detail(path)
        detail["mtime_ns"] -= 57
        return {"detail": detail, "video": {"state": PLAYS, "reason": ""}}

    monkeypatch.setattr(job, "check_file", fake)

    assert job.process_item(_item(video), ctx=job.IntegrityContext("/ffmpeg")).outcome_key == job.OK_KEY
    assert job._saved(video)[0] is not None


def test_the_kind_runs_on_gpu_workers():
    assert JOB_KIND_INTEGRITY not in CPU_ONLY_KINDS


@pytest.mark.parametrize(
    ("gpu", "state", "used"),
    [("INTEL", OK, "INTEL"), ("INTEL", DAMAGED, None), ("INTEL", TRUNCATED, None), ("NVIDIA", DAMAGED, "NVIDIA")],
)
def test_a_holed_file_stays_off_an_intel_gpu(video, monkeypatch, gpu, state, used):
    seen = {}
    monkeypatch.setattr(check_module, "decode_file", lambda ffmpeg, path, **kw: seen.update(kw) or _decoded())
    check_file("/ffmpeg", video, detail=_detail(video, state), gpu=gpu, gpu_device_path="x")

    assert (seen["gpu"], seen["gpu_device_path"]) == (used, "x")


# --- on a node --------------------------------------------------------------------------------------------------------


def test_the_node_gets_the_earlier_read_and_the_gpu(monkeypatch):
    sent = {}

    def fake(op, path, params, **kwargs):
        sent.update(kwargs, op=op, path=path, params=params)
        return {"detail": {"state": OK}, "video": {"state": PLAYS}}

    monkeypatch.setattr(remote_ops, "run_on_node", fake)
    result = remote_ops.integrity_check(
        "/ffmpeg", "/media/Film.mkv", detail={"state": OK}, gpu="NVIDIA", gpu_device_path="cuda:0"
    )

    assert result == {"detail": {"state": OK}, "video": {"state": PLAYS}}
    assert (sent["op"], sent["path"], sent["gpu"]) == (
        protocol.OP_INTEGRITY_CHECK,
        "/media/Film.mkv",
        ("NVIDIA", "cuda:0"),
    )
    assert sent["params"] == {"detail": {"state": OK}, "nice_level": 10}


@pytest.mark.parametrize("cls", [decode.DecodeError, FileChanged])
def test_a_node_error_keeps_its_class(monkeypatch, cls):
    def fake(*args, **kwargs):
        raise NodeTaskError(protocol.KIND_FAILED, "why", error_type=cls.__name__)

    monkeypatch.setattr(remote_ops, "run_on_node", fake)
    with pytest.raises(cls):
        remote_ops.integrity_check("/ffmpeg", "/media/Film.mkv")


def test_the_node_checks_with_its_own_ffmpeg(monkeypatch):
    seen = {}
    monkeypatch.setattr(ops, "_node_ffmpeg", lambda: "/node/ffmpeg")
    monkeypatch.setattr(
        check_module, "check_file", lambda ffmpeg, path, **kw: seen.update(kw, ffmpeg=ffmpeg, path=path) or {"ok": 1}
    )
    ctx = SimpleNamespace(
        gpu=("INTEL", "/dev/dri/renderD128"),
        cancel_check=lambda: False,
        pause_check=lambda: False,
        report=lambda *a, **kw: None,
    )

    assert ops.OPS[protocol.OP_INTEGRITY_CHECK](ctx, "/node/Film.mkv", {"detail": None, "nice_level": 5}) == {"ok": 1}
    assert (seen["gpu"], seen["gpu_device_path"]) == ("INTEL", "/dev/dri/renderD128")
    assert (seen["ffmpeg"], seen["path"], seen["detail"], seen["nice_level"]) == (
        "/node/ffmpeg",
        "/node/Film.mkv",
        None,
        5,
    )


# --- the folder limit for one job type --------------------------------------------------------------------------------


def _busy(path: str, job_id: str) -> SimpleNamespace:
    return SimpleNamespace(is_busy=True, current_task=path, current_job_id=job_id)


@pytest.mark.parametrize(("kind", "full"), [(JOB_KIND_INTEGRITY, ("/usb",)), (JOB_KIND_PREVIEWS, ()), (None, ())])
def test_a_limit_for_one_job_type_holds_back_only_that_type(kind, full):
    limits = (ReadLimit("/usb", 2, JOB_KIND_INTEGRITY), ReadLimit("/usb", 8))
    workers = [_busy("/usb/a", "c"), _busy("/usb/b", "c"), _busy("/usb/d", "p")]
    kinds = {"c": JOB_KIND_INTEGRITY, "p": JOB_KIND_PREVIEWS}

    assert full_folders(limits, workers, kind=kind, job_kinds=kinds) == full


def test_a_limit_for_one_job_type_does_not_count_the_others():
    workers = [_busy("/usb/a", "c"), _busy("/usb/d", "p")]
    kinds = {"c": JOB_KIND_INTEGRITY, "p": JOB_KIND_PREVIEWS}
    limits = (ReadLimit("/usb", 2, JOB_KIND_INTEGRITY),)

    assert full_folders(limits, workers, kind=JOB_KIND_INTEGRITY, job_kinds=kinds) == ()


def test_the_job_type_is_kept_when_the_limits_are_saved():
    rows = [{"path": "/usb", "max_files": 4, "job_type": "integrity"}, {"path": "/usb", "max_files": 8}]

    assert validate_read_limits(rows) == rows
    assert parse_read_limits(rows) == (ReadLimit("/usb", 4, "integrity"), ReadLimit("/usb", 8))
    with pytest.raises(ValueError, match="job type"):
        validate_read_limits([{"path": "/usb", "max_files": 4, "job_type": "nope"}])


# --- the API ----------------------------------------------------------------------------------------------------------


def test_the_results_show_the_file_and_the_video_apart(client, video, tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_DIR", str(tmp_path))
    _save("/m/Film.mkv", _detail(video), {"state": ERRORS, "reason": "30 decoding errors near 1:01"})
    _save("/m/Read only.mkv", _detail(video), None)
    body = client.get("/api/integrity/files?show=all", headers=api_headers()).get_json()

    rows = {row["name"]: row for row in body["files"]}
    assert (body["total"], body["summary"]["played"]) == (2, 1)
    assert rows["Film.mkv"]["file"]["label"] == "Complete"
    assert rows["Film.mkv"]["video"] == {
        "state": ERRORS,
        "label": "Errors",
        "reason": "30 decoding errors near 1:01",
    }
    assert rows["Read only.mkv"]["video"]["label"] == "Not checked yet"


@pytest.mark.parametrize("query", ["show=nope", "offset=-1", "limit=x", "q=" + "a" * 201])
def test_a_bad_query_is_a_400(client, query):
    assert client.get(f"/api/integrity/files?{query}", headers=api_headers()).status_code == 400


@pytest.mark.parametrize(("sent", "again"), [({}, False), ({"again": True}, True)])
def test_starting_a_check(client, monkeypatch, sent, again):
    calls: list[dict] = []
    fake = SimpleNamespace(to_dict=lambda: {"id": "x"})
    monkeypatch.setattr(job, "create_integrity_job", lambda **kw: calls.append(kw) or fake)
    resp = client.post("/api/integrity/jobs", json=sent, headers=api_headers())

    assert resp.status_code == 201, resp.get_json()
    assert calls[0]["library_name"] == "File check: all libraries"
    assert (calls[0]["sort_by"], calls[0]["redo_older"], calls[0]["priority"]) == ("newest", again, 3)


def test_the_page_renders(client):
    with client.session_transaction() as session:
        session["authenticated"] = True
    resp = client.get("/file-check")

    assert resp.status_code == 200
    assert b'id="fcRows"' in resp.data
