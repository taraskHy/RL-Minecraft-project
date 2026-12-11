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
