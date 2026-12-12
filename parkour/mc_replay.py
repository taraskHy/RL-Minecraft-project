"""Play saved recordings back in real Minecraft, to watch or film them in a Minecraft client.

    python -m parkour.mc_replay results/games/v2-live-showcase --viewer YourMinecraftName
    run.cmd replay results\\games\\v2-live-showcase --viewer YourMinecraftName [--courses 0,2] [--camera follow]
    run.cmd replay showcase --viewer YourMinecraftName --record videos\\real-minecraft     (Windows: one video per course)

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

``showcase`` in place of a folder is a mixed set from the archive (``SHOWCASE``): the hand-designed courses, then a
few completed courses of each kind (standard, obstacles, one and two neos, slime, water, ice, shaped blocks,
ladders), the first ones in each recording that match, so the choice is fixed and not picked by eye.

``--record DIR`` (Windows) films each course to its own file, DIR/NN_kind_name.mp4, with ffmpeg's screen capture of
the Minecraft window (``gdigrab``): from the course's title to its result, without the building in between. The
Minecraft window must stay open and visible (not minimized or covered) while it records; nothing else is needed.

This is display only: no reported number comes from it, and it writes nothing under ``results/``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import sys
import subprocess
import tempfile
import time
from pathlib import Path

from .env import YAW_STEPS_DEG
from .paths import BRIDGE, NODE, RUNS

STYLES = ("grass", "stone", "rainbow")
CAMERAS = ("chase", "overview", "follow", "free")
GAMES = Path(__file__).resolve().parents[1] / "results" / "games"
ROUTER_JSON = Path(__file__).resolve().parents[1] / "results" / "routing" / "router_policy.json"  # the shipped router
SHAPE_TOP = {s["name"]: max(b[4] for b in s["boxes"])
             for s in json.loads((Path(__file__).resolve().parents[1] / "configs" / "block_shapes.json").read_text())["shapes"]}

# The "showcase" set: (recording, kind shown in the title and file name, course filter, how many).
# Completed courses only, the first ones in course order that pass the filter.
SHOWCASE = [
    ("v2-live-showcase", "Hand-designed", None, 3),
    ("v2-live", "Standard", lambda c: c.get("level", 0) >= 3, 3),
    ("v2-live-obstacles", "Obstacles", lambda c: c.get("level", 0) >= 3, 2),
    ("single41-live-skill-d4", "One neo", None, 3),
    ("two53-live-skill-t1", "Two neos", None, 2),
    ("slime56-live-skill-sp3c", "Slime", None, 3),
    ("water101-live-skill-w1-u300", "Water", None, 3),
    ("skill-replays-live-65", "Ice", lambda c: bool(c.get("ice")), 3),
    ("skill-replays-live-65", "Shaped blocks", lambda c: bool(c.get("shapes")), 3),
    ("skill-replays-live-65", "Ladders", lambda c: bool(c.get("ladders")), 2),
]

# The "hard" set: every completed course of the hard kinds (0 = no limit); a course in two groups plays once.
HARD = [  # neo, two-neo and standard: the runs where the learned router chose the route (its decisions are shown)
    ("single41-live-skill-d4-router", "One neo", None, 0),
    ("two53-live-skill-t1-router", "Two neos", None, 0),
    ("../routing/route_live", "Hard standard", lambda c: c.get("level", 0) >= 4, 0),
    ("skill-replays-live-65", "Ice", lambda c: bool(c.get("ice")), 0),
    ("skill-replays-live-65", "Shaped blocks", lambda c: bool(c.get("shapes")), 0),
    ("skill-replays-untrained-live", "Untrained shapes", lambda c: bool(c.get("shapes")), 0),
]
# The "gallery" set: every completed course worth a look, photographed by --photos for picking what to record.
GALLERY = HARD + [
    ("../routing/route_live_obstacles", "Hard obstacles", lambda c: c.get("level", 0) >= 4, 0),
    ("slime56-live-skill-sp3c", "Slime", None, 0),
    ("water101-live-skill-w1-u300", "Water", None, 0),
    ("skill-replays-live-65", "Ladders", lambda c: bool(c.get("ladders")), 0),
    ("v2-live-showcase", "Hand-designed", None, 0),
]
SETS = {"showcase": SHOWCASE, "hard": HARD, "gallery": GALLERY}


def wrap(yaw: float) -> float:
    """Yaw in [-pi, pi), as the bot and the simulator keep it."""
    return (yaw + math.pi) % (2 * math.pi) - math.pi


def load_recording(folder: Path) -> tuple[list[dict], list[dict]]:
    """The courses and the episodes of a recorded run folder (``courses.json``, ``episodes.jsonl[.gz]``)."""
    folder = Path(folder)
    if folder.is_dir():
        cfile, plain, packed = folder / "courses.json", folder / "episodes.jsonl", folder / "episodes.jsonl.gz"
    else:  # a prefix, as results/routing/route_live: route_live_courses.json, route_live_episodes.jsonl.gz
        cfile = folder.with_name(folder.name + "_courses.json")
        plain, packed = (folder.with_name(folder.name + "_episodes.jsonl" + x) for x in ("", ".gz"))
    courses = json.loads(cfile.read_text())["courses"]
    if plain.exists():
        text = plain.read_text()
    elif packed.exists():
        with gzip.open(packed, "rt") as f:
            text = f.read()
    else:
        raise SystemExit(f"{folder} has no episodes.jsonl or episodes.jsonl.gz")
    episodes = [json.loads(line) for line in text.splitlines() if line.strip()]
    return courses, episodes


def run_spec(folder: Path) -> str:
    """How a picks file names this recording: relative to results/games/ (../routing/PREFIX for the router's)."""
    try:
        return Path(os.path.relpath(Path(folder).resolve(), GAMES.resolve())).as_posix()
    except ValueError:  # another drive
        return str(folder)


def summary_of(folder: Path) -> dict:
    """The run's summary.json (or PREFIX_summary.json), {} if there is none."""
    folder = Path(folder)
    f = folder / "summary.json" if folder.is_dir() else folder.with_name(folder.name + "_summary.json")
    return json.loads(f.read_text()) if f.exists() else {}


def platform_reached(course: dict, episode: dict) -> list[int]:
    """The highest platform reached before each tick's action (0 at the start), as the bot counts it
    (``scripts/make_real_replays.py``): standing on a platform's top, beyond the last one reached."""
    shapes = {int(k): v for k, v in (course.get("shapes") or {}).items()}
    tops = [p[4] + SHAPE_TOP.get(shapes.get(k), 1.0) for k, p in enumerate(course["platforms"])]
    cp, out = 0, [0]
    for row in episode["traj"]:
        x, y, z, on = row[0], row[1], row[2], row[6]
        if on:
            for k, (x0, x1, z0, z1, _) in enumerate(course["platforms"]):
                if k > cp and abs(y - tops[k]) < 1e-6 and x + 0.3 > x0 and x - 0.3 < x1 + 1 and z + 0.3 > z0 and z - 0.3 < z1 + 1:
                    cp = k
        out.append(cp)
    return out


def skill_ticks(course: dict, episode: dict, cp_at: list[int]) -> str | None:
    """Which network acted on each tick: "1" the skill, "0" the policy. The skill plays while the platform reached is
    one of the course list's ``skill_cps`` (or, with the learned router, the run's ``skill_at``). Checked against the
    run's own skill tick count; None when the run had no skill or the count differs."""
    if "skill_ticks" not in episode:
        return None
    at = set(episode["skill_at"] if "skill_at" in episode else course.get("skill_cps") or [])
    ctrl = "".join("1" if cp_at[t] in at else "0" for t in range(len(episode["actions"])))
    return ctrl if ctrl.count("1") == episode["skill_ticks"] else None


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


def playlist(folder: Path, indices: list[int] | None = None, only: str = "all", limit: int = 0, kind: str = "",
             keep=None) -> dict:
    """The courses and frames the replay bot plays, in course order (``indices`` keeps their given order).
    ``keep(course)`` filters the courses; ``kind`` is shown above each title."""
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
        if keep is not None and not keep(courses[i]):
            continue
        cp_at = platform_reached(courses[i], e)
        items.append({"index": i, "label": label(courses[i], e), "kind": kind, "run": Path(folder).name,
                      "run_spec": run_spec(folder),
                      "result": e["result"], "ticks": e["ticks"],
                      "platform": e["cp"], "platforms": len(courses[i]["platforms"]),
                      "course": courses[i], "frames": frames(e),
                      "actions": e["actions"], "cp": cp_at, "skill": skill_ticks(courses[i], e, cp_at),
                      "router": "plans" in e, "_episode": e})
        if limit and len(items) >= limit:
            break
    if not items:
        raise SystemExit("no episode matches; check --courses and --only")
    summary = summary_of(folder)
    for it in items:
        it["policy_name"] = network_name(summary.get("checkpoint", "final_policy"))
        it["skill_name"] = network_name(summary["skill"]) if summary.get("skill") else ""
    if any(it["router"] for it in items):
        add_router_decisions(items, summary)
    for it in items:
        del it["_episode"]
    return {"source": str(folder), "items": items}


NETWORK_NAMES = {"final_policy": "Final policy", "combined_policy": "One network (all skills)", "neo_skill": "Neo skill",
                 "slime_skill": "Slime skill", "water_skill": "Water skill", "posts_skill": "Posts skill"}


def network_name(path: str) -> str:
    """A shipped network's name for the screen, from its checkpoint path."""
    stem = Path(path.replace("\\", "/")).stem
    return NETWORK_NAMES.get(stem, stem.replace("_", " ").capitalize())


def add_router_decisions(items: list[dict], summary: dict) -> None:
    """The learned router's decisions and options at each one (bridge/router_trace.js), for the router-mode items;
    kept only where they reproduce the run's recorded plans exactly."""
    routed = [it for it in items if it["router"]]
    cfg = {"blocked": summary["router_blocked"]} if summary.get("router_blocked", "drop") != "drop" else {}
    job = {"router": str(ROUTER_JSON), "fill": summary.get("router_fill", "policy"), "cfg": cfg,
           "items": [{"course": it["course"], "init": it["_episode"]["init"], "traj": it["_episode"]["traj"],
                      "plans": it["_episode"]["plans"]} for it in routed]}
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.json", Path(tmp) / "out.json"
        src.write_text(json.dumps(job))
        subprocess.run([node_binary(), str(BRIDGE / "router_trace.js"), str(src), str(dst)], check=True, cwd=str(BRIDGE))
        out = json.loads(dst.read_text())
    for it, tr in zip(routed, out):
        if tr["same"]:
            it["decisions"] = tr["decisions"]
        else:
            it["router"] = False
            print(f"router decisions of {it['run']} course {it['index']} differ from the recording: not shown", flush=True)


def showcase(name: str = "showcase") -> dict:
    """A named set of completed courses from results/games/ (``SETS``: ``showcase`` or ``hard``)."""
    items, seen = [], set()
    for run, kind, keep, n in SETS[name]:
        for it in playlist(GAMES / run, only="success", kind=kind, keep=keep)["items"]:
            if (run, it["index"]) in seen:
                continue
            seen.add((run, it["index"]))
            items.append(it)
            n -= 1
            if n == 0:
                break
    return {"source": name + " (" + ", ".join(sorted({r for r, *_ in SETS[name]})) + ")", "items": items}


def picks(path: Path) -> dict:
    """The courses listed in a picks file (the gallery's "Download picks"): one per line, RUN<TAB>INDEX<TAB>KIND, RUN as
    in ``SETS`` (a folder under results/games/, or ../routing/PREFIX)."""
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        run, index, kind = (line.split("\t") + ["", ""])[:3]
        items += playlist(GAMES / run, [int(index)], kind=kind)["items"]
    return {"source": f"picks from {path}", "items": items}


def video_name(n: int, item: dict) -> str:
    """NN_kind_name.mp4, safe as a Windows file name."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", f"{item.get('kind') or item['run']}_{item['label']}").strip("-").lower()
    return f"{n:02d}_{slug}.mp4"


def ffmpeg_binary() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        found = shutil.which("ffmpeg")
        if not found:
            raise SystemExit("--record needs ffmpeg: pip install imageio-ffmpeg (or put ffmpeg on the PATH)")
        return found


def minecraft_window() -> str:
    """The title of the open Minecraft window (Windows), for ffmpeg's gdigrab."""
    if sys.platform != "win32":
        raise SystemExit("--record captures the Minecraft window with gdigrab, which is Windows only")
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    titles = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if buf.value.startswith("Minecraft") and "Launcher" not in buf.value:
                titles.append(buf.value)
        return True

    user32.EnumWindows(visit, 0)
    if not titles:
        raise SystemExit("no Minecraft window found: open Minecraft Java 1.21.4 before --record")
    return titles[0]


class Recorder:
    """One ffmpeg screen capture of the Minecraft window per course."""

    def __init__(self, folder: Path, fps: int = 30):
        self.folder, self.fps = Path(folder), fps
        self.folder.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = ffmpeg_binary()
        self.proc = None

    def start(self, name: str) -> None:
        self.stop()
        window = minecraft_window()  # looked up each time: its title changes when it joins a server
        self.path = self.folder / name
        self.proc = subprocess.Popen(
            [self.ffmpeg, "-y", "-loglevel", "error", "-f", "gdigrab", "-framerate", str(self.fps), "-draw_mouse", "0",
             "-i", f"title={window}", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "20", "-pix_fmt", "yuv420p", str(self.path)], stdin=subprocess.PIPE)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.communicate(b"q", timeout=30)  # ffmpeg ends the file cleanly on q
            print(f"saved {self.path}", flush=True)
        self.proc = None


class Photographer:
    """Single-frame captures of the Minecraft window for the gallery (``--photos``)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        (self.folder / "img").mkdir(parents=True, exist_ok=True)
        self.ffmpeg = ffmpeg_binary()

    def shoot(self, n: int, k: int) -> None:
        out = self.folder / "img" / f"{n + 1:03d}_{k}.jpg"
        subprocess.run([self.ffmpeg, "-y", "-loglevel", "error", "-f", "gdigrab", "-draw_mouse", "0",
                        "-i", f"title={minecraft_window()}", "-frames:v", "1", "-vf", "scale=1280:-2", "-q:v", "4",
                        str(out)], timeout=30)


ANGLES = ("from the side", "from behind the start", "from above")


def write_gallery(folder: Path, plan: dict) -> Path:
    """folder/index.html: a card per course with its photos (img/NNN_K.jpg), its facts and a pick box; the picks
    download as picks.txt for ``run.cmd replay picks.txt --viewer NAME --record DIR``."""
    cards = []
    for n, it in enumerate(plan["items"]):
        decisions = it.get("decisions") or []
        cards.append({
            "n": n + 1, "kind": it["kind"], "label": it["label"], "run": it["run_spec"], "index": it["index"],
            "level": it["course"].get("level", 0), "jumps": len(it["course"]["platforms"]) - 1,
            "seconds": round(it["ticks"] / 20, 2), "router": bool(decisions),
            "choices": sum(1 for d in decisions if len(d["options"]) > 1),
            "skill": it.get("skill_name") if it.get("skill") and "1" in it["skill"] else "",
            "imgs": [f"img/{n + 1:03d}_{k}.jpg" for k in range(len(ANGLES))]})
    html = (Path(__file__).resolve().parents[1] / "scripts" / "course_gallery_template.html").read_text(encoding="utf-8")
    out = Path(folder) / "index.html"
    out.write_text(html.replace("__CARDS__", json.dumps(cards)).replace("__ANGLES__", json.dumps(ANGLES)),
                   encoding="utf-8")
    return out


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
    ap.add_argument("run", help="a recorded run folder, e.g. results/games/v2-live-showcase, or a named set: 'showcase' (a mix) or 'hard' (every completed neo, two-neo, ice, shaped-block and level 4-5 course)")
    ap.add_argument("--viewer", default="", help="your Minecraft name: the bot waits for you to join, then starts")
    ap.add_argument("--courses", default="", help="course indices to play, in this order (e.g. 0,3,7); default all")
    ap.add_argument("--only", default="all", choices=("all", "success", "fail"), help="keep only these outcomes")
    ap.add_argument("--limit", type=int, default=0, help="at most this many courses")
    ap.add_argument("--camera", default="chase", choices=CAMERAS,
                    help="chase: behind the bot, following it; overview: beside the course; follow: the bot's eyes")
    ap.add_argument("--style", default="grass", choices=STYLES,
                    help="block look: grass platforms, plain stone (as the live runs) or coloured concrete")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = half speed)")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds on the start and on the last frame of each course")
    ap.add_argument("--no-titles", action="store_true", help="no course title and result on screen")
    ap.add_argument("--no-overlay", action="store_true", help="no live overlay (router options, network, keys, progress)")
    ap.add_argument("--loop", action="store_true", help="start again after the last course (stop with Ctrl+C)")
    ap.add_argument("--record", default="", help="Windows: save each course as its own video in this folder")
    ap.add_argument("--photos", default="", help="Windows: photograph each course from a few angles into this folder "
                                                 "and write a gallery page there (index.html) to pick courses from")
    ap.add_argument("--port", type=int, default=25570)
    ap.add_argument("--no-server", action="store_true", help="use a server already running on --port")
    a = ap.parse_args(argv)

    indices = [int(x) for x in a.courses.split(",") if x.strip()] if a.courses else None
    if a.photos and a.record:
        raise SystemExit("--photos and --record are separate runs")
    if (a.record or a.photos) and not a.viewer:
        raise SystemExit("--record films your Minecraft window: give --viewer with your Minecraft name")
    if a.record and a.loop:
        raise SystemExit("--record and --loop do not go together")
    if a.run in SETS:
        plan = showcase(a.run)
    elif a.run.endswith(".txt"):
        plan = picks(Path(a.run))
    else:
        plan = playlist(Path(a.run), indices, a.only, a.limit)
    work = RUNS / f"mc-replay-{time.strftime('%Y%m%d-%H%M%S')}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "playlist.json").write_text(json.dumps(plan))
    print(f"{len(plan['items'])} recorded courses from {plan['source']}", flush=True)
    recorder = Recorder(Path(a.record)) if a.record else Photographer(Path(a.photos)) if a.photos else None
    if a.photos:
        print("gallery page: " + str(write_gallery(Path(a.photos), plan)), flush=True)

    from .server import BOT_NAME, COURSE_ORIGIN, SPAWN_PAD, Server
    cmd = [node_binary(), str(BRIDGE / "replay_bot.js"), "--playlist", str(work / "playlist.json"),
           "--port", str(a.port), "--username", BOT_NAME,
           "--origin", ",".join(map(str, COURSE_ORIGIN)), "--pad", ",".join(map(str, SPAWN_PAD)),
           "--camera", a.camera, "--style", a.style, "--speed", str(a.speed), "--pause", str(a.pause),
           "--titles", "false" if a.no_titles else "true",
           "--overlay", "false" if a.no_overlay or a.photos else "true",
           "--photos", "true" if a.photos else "false", "--loop", "true" if a.loop else "false",
           "--viewer", a.viewer]
    if a.viewer:
        print(f"Join 127.0.0.1:{a.port} in Minecraft Java 1.21.4 as {a.viewer} to watch.", flush=True)
    if a.no_server:
        run_bot(cmd, plan, recorder)
        return
    with open(work / "server.log", "w") as slog, Server(a.port, log=slog):
        try:
            run_bot(cmd, plan, recorder)
        except KeyboardInterrupt:
            print("stopped", flush=True)


def run_bot(cmd: list[str], plan: dict, recorder: "Recorder | Photographer | None") -> None:
    """Runs the replay bot, echoing its log; with a recorder, its ``film-start N`` / ``film-end N`` marks start and
    stop one video per course."""
    proc = subprocess.Popen(cmd, cwd=str(BRIDGE), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            shot = re.match(r"\[replay\] photo (\d+) (\d+)", line)
            if shot and isinstance(recorder, Photographer):
                recorder.shoot(int(shot.group(1)), int(shot.group(2)))
                proc.stdin.write("shot\n")  # the bot waits for this before it moves the camera
                proc.stdin.flush()
                continue
            m = re.match(r"\[replay\] film-(start|end) (\d+)", line)
            if m and isinstance(recorder, Recorder):
                n = int(m.group(2))
                if m.group(1) == "start":
                    recorder.start(video_name(n + 1, plan["items"][n]))
                else:
                    recorder.stop()
    finally:
        if isinstance(recorder, Recorder):
            recorder.stop()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
    if proc.returncode:
        raise SystemExit(f"replay bot ended with code {proc.returncode}")


if __name__ == "__main__":
    main()
