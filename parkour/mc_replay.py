"""Play saved recordings back in real Minecraft, to watch or film them in a Minecraft client.

    python -m parkour.mc_replay results/games/v2-live-showcase --viewer YourMinecraftName
    run.cmd replay results\\games\\v2-live-showcase --viewer YourMinecraftName [--courses 0,2] [--camera follow]

A recording is a run folder written by ``parkour.live`` (``results/games/NAME`` or ``runs/NAME``): its
``courses.json`` and ``episodes.jsonl`` (or ``.gz``). Each episode holds the start state, the action of every tick
and the bot's position after it. This module turns each chosen episode into frames (position, yaw, on ground,
sprinting; the yaw follows from the recorded actions, as in ``scripts/make_real_replays.py``), starts the local
server (``parkour.server``) and runs ``bridge/replay_bot.js``. The bot builds each course with ordinary Minecraft
blocks and moves along the recorded frames, so a player who joins 127.0.0.1 with Minecraft Java 1.21.4 sees the
saved run in the real game: textures, sky, lighting and a player model. Nothing is simulated or decided here; the
bot only retraces positions, so the outcome on screen is the recorded one.

The viewer is put in spectator mode. ``--camera overview`` (the default) places them beside and above each course,
looking at it; ``follow`` watches from the bot's eyes; ``free`` leaves them where they fly. Record the screen with
any capture tool (OBS, the Xbox Game Bar on Windows: Win+Alt+R); F1 hides Minecraft's own interface.

This is display only: no reported number comes from it, and it writes nothing under ``results/``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

from .env import YAW_STEPS_DEG
from .paths import BRIDGE, NODE, RUNS

STYLES = ("grass", "stone", "rainbow")
CAMERAS = ("overview", "follow", "free")


def wrap(yaw: float) -> float:
    """Yaw in [-pi, pi), as the bot and the simulator keep it."""
    return (yaw + math.pi) % (2 * math.pi) - math.pi


def load_recording(folder: Path) -> tuple[list[dict], list[dict]]:
    """The courses and the episodes of a recorded run folder (``courses.json``, ``episodes.jsonl[.gz]``)."""
    folder = Path(folder)
    courses = json.loads((folder / "courses.json").read_text())["courses"]
    plain, packed = folder / "episodes.jsonl", folder / "episodes.jsonl.gz"
    if plain.exists():
        text = plain.read_text()
    elif packed.exists():
        with gzip.open(packed, "rt") as f:
            text = f.read()
    else:
        raise SystemExit(f"{folder} has no episodes.jsonl or episodes.jsonl.gz")
    episodes = [json.loads(line) for line in text.splitlines() if line.strip()]
    return courses, episodes


def frames(episode: dict) -> list[list[float]]:
    """One frame per tick, the start state first: ``[x, y, z, yaw, on_ground, sprint]`` in course coordinates.

    ``traj[i]`` is the state after the tick of ``actions[i]``, whose yaw step the bot applied before that tick."""
    init = episode["init"]
    yaw = init["yaw"]
    out = [[*init["pos"], yaw, 1 if init.get("onGround", True) else 0, 0]]
    for row, action in zip(episode["traj"], episode["actions"]):
        yaw = wrap(yaw + math.radians(YAW_STEPS_DEG[action[4]]))
        out.append([row[0], row[1], row[2], yaw, int(row[6]), int(action[3] == 1)])
    return out


def label(course: dict, episode: dict) -> str:
    """The title shown on screen before a course."""
    if course.get("name"):
        return course["name"].replace("_", " ").replace("-", " ").capitalize()
    return f"Level {episode.get('level', course.get('level', 0))}, course {episode['index']}"


def playlist(folder: Path, indices: list[int] | None = None, only: str = "all", limit: int = 0) -> dict:
    """The courses and frames the replay bot plays, in course order (``indices`` keeps their given order)."""
    courses, episodes = load_recording(folder)
    by_index = {e["index"]: e for e in episodes}
    order = indices if indices else sorted(by_index)
    items = []
    for i in order:
        if i not in by_index:
            raise SystemExit(f"{folder} has no episode for course {i} (it has {len(by_index)}: "
                             f"{min(by_index)}..{max(by_index)})")
        e = by_index[i]
        if only != "all" and (e["result"] == "success") != (only == "success"):
            continue
        if not e.get("actions"):
            continue  # nothing was played on this course
        items.append({"index": i, "label": label(courses[i], e), "result": e["result"], "ticks": e["ticks"],
                      "platform": e["cp"], "platforms": len(courses[i]["platforms"]),
                      "course": courses[i], "frames": frames(e)})
        if limit and len(items) >= limit:
            break
    if not items:
        raise SystemExit("no episode matches; check --courses and --only")
    return {"source": str(folder), "items": items}


def node_binary() -> str:
    """The portable Node from setup.cmd on Windows, else ``node`` on the PATH."""
    if NODE.exists():
        return str(NODE)
    found = shutil.which("node")
    if not found:
        raise SystemExit("Node.js not found. Run setup.cmd (Windows) or install Node 22 and `pnpm install` in bridge/.")
    return found


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a recorded run folder, e.g. results/games/v2-live-showcase")
    ap.add_argument("--viewer", default="", help="your Minecraft name: the bot waits for you to join, then starts")
    ap.add_argument("--courses", default="", help="course indices to play, in this order (e.g. 0,3,7); default all")
    ap.add_argument("--only", default="all", choices=("all", "success", "fail"), help="keep only these outcomes")
    ap.add_argument("--limit", type=int, default=0, help="at most this many courses")
    ap.add_argument("--camera", default="overview", choices=CAMERAS)
    ap.add_argument("--style", default="grass", choices=STYLES,
                    help="block look: grass platforms, plain stone (as the live runs) or coloured concrete")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = half speed)")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds on the start and on the last frame of each course")
    ap.add_argument("--no-titles", action="store_true", help="no course title and result on screen")
    ap.add_argument("--loop", action="store_true", help="start again after the last course (stop with Ctrl+C)")
    ap.add_argument("--port", type=int, default=25570)
    ap.add_argument("--no-server", action="store_true", help="use a server already running on --port")
    a = ap.parse_args(argv)

    indices = [int(x) for x in a.courses.split(",") if x.strip()] if a.courses else None
    plan = playlist(Path(a.run), indices, a.only, a.limit)
    work = RUNS / f"mc-replay-{time.strftime('%Y%m%d-%H%M%S')}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "playlist.json").write_text(json.dumps(plan))
    print(f"{len(plan['items'])} recorded courses from {a.run}", flush=True)

    from .server import BOT_NAME, COURSE_ORIGIN, SPAWN_PAD, Server
    cmd = [node_binary(), str(BRIDGE / "replay_bot.js"), "--playlist", str(work / "playlist.json"),
           "--port", str(a.port), "--username", BOT_NAME,
           "--origin", ",".join(map(str, COURSE_ORIGIN)), "--pad", ",".join(map(str, SPAWN_PAD)),
           "--camera", a.camera, "--style", a.style, "--speed", str(a.speed), "--pause", str(a.pause),
           "--titles", "false" if a.no_titles else "true", "--loop", "true" if a.loop else "false",
           "--viewer", a.viewer]
    if a.viewer:
        print(f"Join 127.0.0.1:{a.port} in Minecraft Java 1.21.4 as {a.viewer} to watch.", flush=True)
    if a.no_server:
        subprocess.run(cmd, check=True, cwd=str(BRIDGE))
        return
    with open(work / "server.log", "w") as slog, Server(a.port, log=slog):
        try:
            subprocess.run(cmd, check=True, cwd=str(BRIDGE))
        except KeyboardInterrupt:
            print("stopped", flush=True)


if __name__ == "__main__":
    main()
