"""The real-Minecraft replay's frames (parkour/mc_replay.py): recorded positions, yaw from the recorded actions."""
import math
from pathlib import Path

import pytest

from parkour.env import YAW_STEPS_DEG
from parkour.mc_replay import frames, load_recording, playlist, wrap

GAMES = Path(__file__).resolve().parents[1] / "results" / "games"
RUN = GAMES / "v2-live-showcase"


def test_frames_follow_the_recording():
    courses, episodes = load_recording(RUN)
    assert len(courses) == len(episodes) == 4
    for e in episodes:
        f = frames(e)
        assert len(f) == len(e["traj"]) + 1 == e["ticks"] + 1
        assert f[0][:3] == e["init"]["pos"] and f[0][3] == e["init"]["yaw"]
        yaw = e["init"]["yaw"]
        for row, a, fr in zip(e["traj"], e["actions"], f[1:]):
            yaw = wrap(yaw + math.radians(YAW_STEPS_DEG[a[4]]))
            assert fr[:3] == row[:3]
            assert fr[3] == pytest.approx(yaw, abs=1e-12) and -math.pi <= fr[3] < math.pi
            assert fr[4] == row[6] and fr[5] == (a[3] == 1)


def test_playlist_selection():
    full = playlist(RUN)
    assert [it["index"] for it in full["items"]] == [0, 1, 2, 3]
    assert full["items"][0]["label"] == "Tour"
    picked = playlist(RUN, [2, 0])
    assert [it["index"] for it in picked["items"]] == [2, 0]
    fails = playlist(RUN, only="fail")
    assert all(it["result"] != "success" for it in fails["items"]) and fails["items"]
    assert len(playlist(RUN, limit=1)["items"]) == 1
    with pytest.raises(SystemExit):
        playlist(RUN, [99])


def test_every_archived_recording_loads():
    """Every live or offline recording under results/games/ turns into frames (the archive the pages are built from)."""
    folders = [p for p in sorted(GAMES.iterdir()) if (p / "courses.json").exists() and any(p.glob("episodes.jsonl*"))]
    assert len(folders) > 50
    for folder in folders:
        courses, episodes = load_recording(folder)
        for e in episodes:
            if e.get("actions"):
                assert len(frames(e)) == len(e["traj"]) + 1, folder
                assert e["index"] < len(courses), folder


def test_showcase_set():
    """The mixed set: completed courses of every kind, a fixed choice, distinct video names."""
    from parkour.mc_replay import SHOWCASE, showcase, video_name
    items = showcase()["items"]
    assert all(it["result"] == "success" for it in items)
    kinds = [k for _, k, _, _ in SHOWCASE]
    assert [it["kind"] for it in items] == [k for _, k, _, n in SHOWCASE for _ in range(n)]
    assert {"One neo", "Slime", "Water", "Ice", "Shaped blocks", "Ladders"} <= set(kinds)
    for it in items:
        c = it["course"]
        if it["kind"] == "Ice":
            assert c.get("ice")
        if it["kind"] == "Slime":
            assert c.get("slime")
    names = [video_name(n + 1, it) for n, it in enumerate(items)]
    assert len(set(names)) == len(names) and names[0].startswith("01_hand-designed-")


def test_marks_start_and_stop_one_video_per_course(monkeypatch):
    """run_bot starts a video on each film-start mark and stops it on film-end."""
    import sys
    from parkour import mc_replay

    calls = []

    class FakeRecorder(mc_replay.Recorder):
        def __init__(self):
            pass

        def start(self, name):
            calls.append(("start", name))

        def stop(self):
            calls.append(("stop",))

    plan = playlist(RUN, [0, 2])
    script = ("import sys\nfor i in range(2):\n print(f'[replay] film-start {i}'); print('[replay] x');"
              " print(f'[replay] film-end {i}')\n")
    monkeypatch.setattr(mc_replay, "BRIDGE", Path("."))
    mc_replay.run_bot([sys.executable, "-c", script], plan, FakeRecorder())
    starts = [c[1] for c in calls if c[0] == "start"]
    assert starts == ["01_v2-live-showcase-tour.mp4", "02_v2-live-showcase-sprint.mp4"]
    assert calls[1] == ("stop",)


def test_router_decisions_match_the_recordings():
    """The router's decisions rebuilt from the recorded states (bridge/router_trace.js) are the run's own plans,
    with probabilities over the options it could choose; the network shown on screen adds up to the run's count."""
    import shutil
    if not shutil.which("node"):
        pytest.skip("needs Node")
    plan = playlist(GAMES / "two53-live-skill-t1-router", list(range(8)))
    for it in plan["items"]:
        assert it["router"] and it["decisions"], it["index"]
        for d in it["decisions"]:
            assert abs(sum(p for _, p in d["options"]) - 1) < 1e-9
            assert d["chain"][0] in [r for r, _ in d["options"]]
        assert it["skill"] is not None and set(it["skill"]) <= {"0", "1"}


def test_picks_file_round_trip(tmp_path):
    """A gallery picks file (RUN, INDEX, KIND per line) plays exactly those courses, router recordings included."""
    from parkour.mc_replay import picks
    f = tmp_path / "picks.txt"
    f.write_text("# header\nv2-live-showcase\t2\tHand-designed\n../routing/route_live\t55\tHard standard\n")
    items = picks(f)["items"]
    assert [(it["run_spec"], it["index"], it["kind"]) for it in items] == [
        ("v2-live-showcase", 2, "Hand-designed"), ("../routing/route_live", 55, "Hard standard")]


def test_gallery_page(tmp_path):
    from parkour.mc_replay import playlist as pl, write_gallery
    page = write_gallery(tmp_path, pl(RUN)).read_text(encoding="utf-8")
    assert "__CARDS__" not in page and '"img/001_0.jpg"' in page
