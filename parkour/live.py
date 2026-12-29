"""Run a trained policy on held-out courses outside the simulator, and compare.

    python -m parkour.live --checkpoint runs/NAME/checkpoints/best.pt --out runs/live-NAME
                           [--per-level 5] [--offline] [--viewer YourMinecraftName] [--skill CKPT]

Live mode starts the local void-world server (parkour.server), and the
Mineflayer bot (bridge/parkour_bot.js) plays every course in real Minecraft.
Offline mode runs the same JavaScript episode loop on prismarine-physics
without a server (bridge/offline_bot.js). With --skill (the neo-skill mode,
parkour.neo_skill) a second network plays each neo's block in both bots and in
the simulator re-run: with the course list at the course's skill_cps
(neo_assist.skill_cps), or with --router and --router-blocked keep where the
router's decisions hand it over (route_neo.evaluate_routed_neo with skill).

Afterwards, every episode is checked two ways:
* replay: the recorded actions are re-simulated in the Python simulator from
  the recorded start state, and the positions are compared tick by tick;
* policy: the same network plays the same course in the simulator, and the
  outcomes are compared.
Results: OUT/episodes.jsonl (every tick), OUT/summary.json, OUT/summary.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import courses as C
from . import physics
from .env import YAW_STEPS_DEG, CoursePool, action_to_controls
from .model import ActorCritic
from .paths import BRIDGE, NODE, ROOT
from .train import evaluate, held_out_courses, obstacle_courses

SETTLE_TICKS = 10


def pick_courses(per_level: int, n_jumps: int = 10, pool_per_level: int = 200, obstacles: bool = False) -> list[C.Course]:
    """The first ``per_level`` held-out test courses of each level (family 1, or 4 with ``obstacles``)."""
    levels = C.load_levels()
    if obstacles:
        allc = obstacle_courses(levels, pool_per_level, n_jumps)
    else:
        allc = held_out_courses(levels, pool_per_level, n_jumps)
    out = []
    for L in range(len(levels)):
        out.extend([c for c in allc if c.level == L][:per_level])
    return out


def load_model(checkpoint: Path, device) -> ActorCritic:
    """Load a checkpoint into an ``ActorCritic`` in eval mode, with the network size and hidden parts it was
    trained with.
    """
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    hidden = tuple(ck["config"].get("hidden", (512, 256, 128)))
    parts = tuple(p for p in ck["config"].get("hide", "").split(",") if p)
    # The checkpoint replaces the CPU constructor's random weights.
    with torch.random.fork_rng(devices=[]):
        model = ActorCritic(obs_dim=ck["model"]["norm.mean"].shape[0], hidden=hidden, hidden_parts=parts).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def replay(courses: list[C.Course], episodes: list[dict]) -> list[dict]:
    """Re-simulate recorded actions from each recorded start state."""
    out = []
    pool = CoursePool(courses, "cpu", C.GRID)
    steps = torch.tensor(YAW_STEPS_DEG, dtype=torch.float64) * (math.pi / 180)
    for ep in episodes:
        if not ep["actions"]:
            out.append({"max_pos_err": None, "ticks": 0})
            continue
        i = ep["index"]
        init = ep["init"]
        s = physics.PlayerState.at(torch.tensor([init["pos"]], dtype=torch.float64), torch.tensor([init["yaw"]], dtype=torch.float64))
        s.vel = torch.tensor([init["vel"]], dtype=torch.float64)
        s.on_ground = torch.tensor([bool(init["onGround"])])
        s.jump_ticks = torch.tensor([int(init["jumpTicks"])])
        s.collided_h = torch.tensor([bool(init["collidedH"])])
        course = torch.tensor([i])
        traj = np.array(ep["traj"])
        err = []
        for t, a in enumerate(ep["actions"]):
            if t >= len(traj):
                break
            a = torch.tensor([a])
            s.yaw = torch.remainder(s.yaw + steps[a[:, 4]] + math.pi, 2 * math.pi) - math.pi
            s = physics.simulate(pool.world, course, s, action_to_controls(a))
            err.append(float(np.abs(s.pos[0].numpy() - traj[t, :3]).max()))
        err = np.array(err)
        first = int(np.argmax(err > 1e-6)) if (err > 1e-6).any() else None
        out.append({"max_pos_err": float(err.max()), "first_divergence_tick": first, "ticks": len(err)})
    return out


def main(argv=None):
    """Command line: play held-out courses with the bot (offline or in real Minecraft) and compare with the
    simulator.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-level", type=int, default=5)
    ap.add_argument("--obstacles", action="store_true", help="play held-out obstacle courses")
    ap.add_argument("--courses-file", default="", help="JSON {\"courses\": [...]} to play instead of held-out courses")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--viewer", default="")
    ap.add_argument("--port", type=int, default=25570)
    ap.add_argument("--stall", type=int, default=200)
    ap.add_argument("--style", default="stone", choices=("stone", "rainbow"),
                    help="block looks in real Minecraft (rainbow: coloured full cubes, same physics)")
    ap.add_argument("--web-viewer", type=int, default=0, help="serve a textured 3D view of the bot on this port")
    ap.add_argument("--hold", type=int, default=0, help="extra milliseconds on the start block before each course")
    ap.add_argument("--first-person", action="store_true", help="web viewer from the bot's eyes")
    ap.add_argument("--planner", action="store_true",
                    help="no course list for the policy: a greedy planner finds platforms in the blocks around the bot")
    ap.add_argument("--planner-config", default="{}", help="JSON overrides of parkour.planner.PlannerConfig")
    ap.add_argument("--router", default="",
                    help="a learned route policy checkpoint (parkour.route_train) instead of the greedy rule; implies "
                         "--planner (no course list); --planner-config still sets the perception and jump limits")
    ap.add_argument("--router-fill", default="", choices=("", "greedy", "policy"),
                    help="slots 2 and 3 with --router (default: the router's training setting)")
    ap.add_argument("--router-blocked", default="", choices=("", "drop", "keep", "plan"),
                    help="with --router: platforms whose straight path is blocked (route_env.RouteConfig.blocked; default "
                         "'plan' with --assist: the neo planner plans the router's blocked choices, parkour.route_neo; "
                         "else 'drop', the planner's rule)")
    ap.add_argument("--fall-rule", default="local", choices=("local", "remaining"))
    ap.add_argument("--assist", default="",
                    help="JSON overrides of parkour.neo_assist.AssistConfig ('{}': defaults): the bot plans its neos "
                         "with a Python search from its exact state, checks each plan with prismarine-physics, plays it; "
                         "with --router, the router's blocked-path choices (--router-blocked plan)")
    ap.add_argument("--skill", default="",
                    help="the neo skill's checkpoint (parkour.neo_skill): it acts instead of the policy while the "
                         "checkpoint is one of the course's skill_cps (neo_assist.skill_cps: each neo's block), in both "
                         "bots and in the simulator re-run; with --router and --router-blocked keep, from each router "
                         "decision whose route crosses a wall in its next two jumps (route_neo.evaluate_routed_neo with "
                         "skill); not with the greedy --planner or --assist")
    ap.add_argument("--skill-blocks", default="neo", choices=("neo", "slime", "special", "water"),
                    help="with --skill and the course list: the blocks it plays (slime: each slime pad's, "
                         "parkour.slime.slime_cps; water: each water jump's, parkour.water.water_cps, a skill with the "
                         "water observation beside the policy)")
    a = ap.parse_args(argv)
    if a.skill_blocks != "neo" and (not a.skill or a.router):
        raise SystemExit("--skill-blocks slime plays a --skill with the course list (no --router)")
    if a.skill and (a.assist or (a.planner and not a.router) or (a.router and a.router_blocked != "keep")):
        # refused before anything is written (route_neo.evaluate_routed_neo refuses the rest, but only in the re-run)
        raise SystemExit("--skill plays with the course list, or with --router and --router-blocked keep (not with "
                         "the greedy --planner or --assist)")
    if a.router:
        a.planner = True
        a.router_blocked = a.router_blocked or ("plan" if a.assist else "drop")
        if (a.router_blocked == "plan") != bool(a.assist):
            raise SystemExit("--router-blocked plan and --assist go together (the neo planner plans the blocked choices)")
    elif a.router_blocked:
        raise SystemExit("--router-blocked needs --router")
    if a.router and a.router_blocked != "drop" and not json.loads(a.planner_config).get("clear_path", True):
        # route_env.Scene refuses it too, but only in the simulator re-run, after the bots have played every course
        raise SystemExit("--router-blocked keep or plan needs the planner's straight-path check (clear_path)")

    from .neo_assist import AssistConfig, assist_fields, courses_from_file, skill_cps
    if a.skill:
        from .env import OBS_DIM, OBS_DIM_WATER
        dims = (load_model(Path(a.skill).resolve(), "cpu").obs_dim, load_model(Path(a.checkpoint).resolve(), "cpu").obs_dim)
        if dims[0] != dims[1] and not (a.skill_blocks == "water" and dims == (OBS_DIM_WATER, OBS_DIM)):
            # evaluate_assisted refuses it too, but only in the simulator re-run, after the bots have played every course
            raise SystemExit("--skill must see the policy's observation (the same obs_dim; with --skill-blocks water, "
                             "the water observation beside a standard policy)")
    assist_cfg = None
    if a.assist:  # refused before anything is written
        if a.planner and not a.router:
            raise SystemExit("--assist needs the course list or the learned router (not the greedy --planner)")
        assist_cfg = AssistConfig(**{"batch": 1, **json.loads(a.assist)})
        if assist_cfg.batch != 1:
            raise SystemExit("the bots reproduce only searches with batch 1")
        if not a.router and (assist_cfg.plan_on or assist_cfg.plan_ahead):
            # neo_assist.evaluate_assisted refuses them too, but only in the simulator re-run, after the bots have played
            raise SystemExit("plan_on and plan_ahead are the learned router's (--router); with the course list use "
                             "jumps 'all'")
        if a.router:
            from .route_env import RouteConfig
            from .route_neo import check_config
            check_config(RouteConfig(blocked="plan"), assist_cfg)
        if not assist_cfg.enabled:
            if a.router:
                raise SystemExit('--router with an assist that is not enabled: use --router-blocked keep instead')
            assist_cfg = None

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    if a.courses_file:  # with their jump specs (Course.from_json leaves them out), which the assist plans by
        courses = courses_from_file(json.loads(Path(a.courses_file).read_text())["courses"])
    else:
        courses = pick_courses(a.per_level, obstacles=a.obstacles)
    course_json = [c.to_json() for c in courses]
    if assist_cfg is not None and not a.router:
        for c, d in zip(courses, course_json):
            d.update(assist_fields(c, assist_cfg))  # takeoffs, targets (past a slime pad: its exit), retry horizons
    if a.skill and not a.router:  # with --router the router's decisions hand the skill each block (no skill_cps)
        for c, d in zip(courses, course_json):
            if a.skill_blocks in ("slime", "special"):
                from .slime import slime_cps, special_cps
                d["skill_cps"] = (slime_cps if a.skill_blocks == "slime" else special_cps)(c)  # (policy.js Episode)
            elif a.skill_blocks == "water":
                from .water import water_cps
                d["skill_cps"] = water_cps(c)
            else:
                d["skill_cps"] = skill_cps(c)  # where the bots' neo skill acts (bridge/policy.js Episode)
    (out / "courses.json").write_text(json.dumps({"courses": course_json}))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(Path(a.checkpoint).resolve(), dev)
    model.export(out / "policy.json", {"checkpoint": str(a.checkpoint)})
    episodes_path = out / "episodes.jsonl"
    skill_model, skill_args = None, []
    if a.skill:  # the bots' copy of the neo skill, as the policy's
        skill_model = load_model(Path(a.skill).resolve(), dev)
        skill_model.export(out / "skill.json", {"checkpoint": str(a.skill)})
        skill_args = ["--skill", str(out / "skill.json")]

    assist_args = []
    if assist_cfg is not None:
        assist_args = ["--assist", json.dumps(dataclasses.asdict(assist_cfg)), "--assist-python", sys.executable,
                       "--assist-checkpoint", str(Path(a.checkpoint).resolve()), "--assist-root", str(ROOT),
                       "--assist-device", "cuda" if torch.cuda.is_available() else "cpu"]
    planner_json = ""
    if a.planner:
        from .planner import PlannerConfig
        planner_cfg = PlannerConfig(**json.loads(a.planner_config))
        planner_json = json.dumps(dataclasses.asdict(planner_cfg))
        if a.router:  # the bot's copy of the route policy (bridge/router.js)
            from .route_policy import load_router
            router = load_router(Path(a.router), dev)
            router_fill = a.router_fill or torch.load(a.router, map_location="cpu", weights_only=False)["config"].get("fill", "greedy")
            router.export(out / "router.json", {"checkpoint": str(a.router)})
            planner_json = json.dumps({**dataclasses.asdict(planner_cfg), "router": str(out / "router.json"), "fill": router_fill,
                                       **({"blocked": a.router_blocked} if a.router_blocked != "drop" else {})})
    t0 = time.time()
    if a.offline:
        subprocess.run([str(NODE), str(BRIDGE / "offline_bot.js"), "--policy", str(out / "policy.json"),
                        "--courses", str(out / "courses.json"), "--out", str(episodes_path),
                        "--settle", str(SETTLE_TICKS), "--stall", str(a.stall), "--planner", planner_json,
                        "--fall-rule", a.fall_rule] + assist_args + skill_args, check=True, cwd=str(BRIDGE))
    else:
        from .server import COURSE_ORIGIN, SPAWN_PAD, Server
        with open(out / "server.log", "w") as slog, Server(a.port, log=slog):
            cmd = [str(NODE), str(BRIDGE / "parkour_bot.js"), "--policy", str(out / "policy.json"),
                   "--courses", str(out / "courses.json"), "--out", str(episodes_path), "--port", str(a.port),
                   "--origin", ",".join(map(str, COURSE_ORIGIN)), "--pad", ",".join(map(str, SPAWN_PAD)),
                   "--stall", str(a.stall), "--style", a.style, "--web-viewer", str(a.web_viewer), "--hold", str(a.hold),
                   "--first-person", "true" if a.first_person else "false", "--planner", planner_json, "--fall-rule", a.fall_rule]
            cmd += assist_args + skill_args
            if a.viewer:
                cmd += ["--viewer", a.viewer]
                print(f"Join 127.0.0.1:{a.port} in Minecraft Java 1.21.4 as {a.viewer} to watch.", flush=True)
            subprocess.run(cmd, check=True, cwd=str(BRIDGE))
    wall = time.time() - t0

    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
    rep = replay(courses, episodes)
    pool = CoursePool(courses, dev, C.GRID)
    if a.router and assist_cfg is not None:  # the neo planner on the router's blocked choices, searching as the service
        from .route_env import RouteConfig, RouteTables
        from .route_neo import evaluate_routed_neo
        from .route_train import router_choosers
        choose, fill = router_choosers(router, True)
        pc = evaluate_routed_neo(model, pool, RouteTables(pool), choose, fill, planner_cfg,
                                 RouteConfig(fill=router_fill, blocked="plan"), assist_cfg, a.stall, settle=SETTLE_TICKS,
                                 fall_rule=a.fall_rule)["per_course"]
        sim = {"success": [c["success"] for c in pc], "ticks": [c["ticks"] for c in pc]}
    elif a.router and skill_model is not None:  # the neo skill where the router's decisions hand it a neo's block
        from .route_env import RouteConfig, RouteTables
        from .route_neo import evaluate_routed_neo
        from .route_train import router_choosers
        choose, fill = router_choosers(router, True)
        pc = evaluate_routed_neo(model, pool, RouteTables(pool), choose, fill, planner_cfg,
                                 RouteConfig(fill=router_fill, blocked="keep"), AssistConfig(enabled=False), a.stall,
                                 settle=SETTLE_TICKS, fall_rule=a.fall_rule, skill=skill_model)["per_course"]
        sim = {"success": [c["success"] for c in pc], "ticks": [c["ticks"] for c in pc],
               "skill_at": [c["skill_at"] for c in pc]}
    elif a.router:
        from .route_env import RouteConfig, RouteTables, evaluate_routed
        from .route_train import router_choosers
        choose, fill = router_choosers(router, True)
        sim = evaluate_routed(model, pool, RouteTables(pool), choose, fill, planner_cfg,
                              RouteConfig(fill=router_fill, blocked=a.router_blocked), a.stall, settle=SETTLE_TICKS,
                              fall_rule=a.fall_rule)["per_course"]
    elif a.planner:
        from .planner import evaluate_planned
        sim = evaluate_planned(model, pool, dev, planner_cfg, a.stall, settle=SETTLE_TICKS, fall_rule=a.fall_rule)["per_course"]
    elif assist_cfg is not None:
        from .neo_assist import evaluate_assisted
        pc = evaluate_assisted(model, pool, dev, assist_cfg, a.stall, settle=SETTLE_TICKS, fall_rule=a.fall_rule)["per_course"]
        sim = {"success": [c["success"] for c in pc], "ticks": [c["ticks"] for c in pc]}
    elif skill_model is not None:  # the neo-skill mode: the skill acts while the checkpoint is one of skill_cps
        from .neo_assist import evaluate_assisted
        pc = evaluate_assisted(model, pool, dev, AssistConfig(enabled=False), a.stall, settle=SETTLE_TICKS,
                               fall_rule=a.fall_rule, skill=skill_model, skill_blocks=a.skill_blocks)["per_course"]
        sim = {"success": [c["success"] for c in pc], "ticks": [c["ticks"] for c in pc]}
    else:
        sim = evaluate(model, pool, dev, a.stall, deterministic=True, settle=SETTLE_TICKS, per_course=True,
                       fall_rule=a.fall_rule)["per_course"]

    rows = []
    for ep, r in zip(episodes, rep):
        i = ep["index"]
        rows.append({"index": i, "name": courses[i].name, "level": ep["level"], "result": ep["result"], "platform": ep["cp"], "n": ep["n"],
                     "ticks": ep["ticks"], "server_corrections": ep.get("server_corrections"),
                     "replay_max_pos_err": r["max_pos_err"], "replay_first_divergence": r.get("first_divergence_tick"),
                     "sim_success": bool(sim["success"][i]), "sim_ticks": int(sim["ticks"][i]),
                     **({"skill_ticks": ep.get("skill_ticks")} if a.skill else {}),
                     # with the router: the checkpoints at which the skill played, here and in the simulator re-run
                     **({"skill_at": ep.get("skill_at"), "sim_skill_at": sim["skill_at"][i]} if a.skill and a.router else {})})
    n_levels = max(c.level for c in courses) + 1
    by_level = {}
    for L in range(n_levels):
        rl = [r for r in rows if r["level"] == L]
        if rl:
            by_level[L] = {"n": len(rl), "success": sum(r["result"] == "success" for r in rl) / len(rl),
                           "sim_success": sum(r["sim_success"] for r in rl) / len(rl)}
    errs = [r["replay_max_pos_err"] for r in rows if r["replay_max_pos_err"] is not None]
    summary = {
        "mode": "offline (prismarine-physics, no server)" if a.offline else "live (Minecraft 1.21.4 server)",
        "checkpoint": str(a.checkpoint), **({"skill": str(a.skill)} if a.skill else {}),
        **({"skill_blocks": a.skill_blocks} if a.skill_blocks != "neo" else {}),
        "courses": len(rows), "wall_seconds": round(wall, 1),
        **({"router": str(a.router), "router_fill": router_fill} if a.router else {}),
        **({"router_blocked": a.router_blocked} if a.router and a.router_blocked != "drop" else {}),
        "success": sum(r["result"] == "success" for r in rows) / max(len(rows), 1),
        "sim_success_same_courses": sum(r["sim_success"] for r in rows) / max(len(rows), 1),
        "outcome_agreement": sum((r["result"] == "success") == r["sim_success"] for r in rows) / max(len(rows), 1),
        "replay_max_pos_err": max(errs) if errs else None,
        "replay_exact_episodes": sum(e is not None and e < 1e-6 for e in errs),
        "by_level": by_level, "episodes": rows,
    }
    if assist_cfg is not None:
        log = [x for ep in episodes for x in ep.get("assist", [])]
        summary["assist"] = {"config": dataclasses.asdict(assist_cfg), "requests": len(log),
                             "found": sum(bool(x.get("found")) for x in log), "verified": sum(bool(x.get("verified")) for x in log),
                             "played": sum(bool(x.get("played")) for x in log),
                             "braked": sum(bool(x.get("braked")) for x in log),
                             "planner_errors": sum(bool(x.get("error")) for x in log),
                             "planner_seconds": round(sum(x.get("seconds") or 0 for x in log), 1)}
        if summary["assist"]["planner_errors"]:  # the service died: these were never searched
            print(f"WARNING: the planner service failed on {summary['assist']['planner_errors']} requests "
                  f"({next(x['error'] for x in log if x.get('error'))}); its counts are not searches", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = [f"# {summary['mode']}", "", f"Checkpoint `{a.checkpoint}`, {len(rows)} courses "
             f"({'from ' + a.courses_file if a.courses_file else 'held-out' + (' with obstacles' if a.obstacles else '') + ', 10 jumps each'}).", "",
             "| Level | Courses | Success here | Success in simulator (same courses) |", "| --- | --- | --- | --- |"]
    if a.skill:  # after the checkpoint's line
        played = sum(r["skill_ticks"] or 0 for r in rows)
        where = ("in each neo's block (from the platform before the takeoff to the one after the target)"
                 if not a.router and a.skill_blocks == "neo" else
                 "in each slime pad's block (from the takeoff onto the pad to the pad's exit)" if a.skill_blocks == "slime" else
                 "in each slime pad's and shaped platform's block (from the takeoff onto it to its exit)"
                 if a.skill_blocks == "special" else
                 "in each water jump's block (from the platform before the takeoff to the exit)"
                 if a.skill_blocks == "water" else
                 "from each router decision whose route crosses a wall in its next jump (for two decisions) or in "
                 "its second (three)")
        same = (f"; at the simulator's checkpoints on {sum(r['skill_at'] == r['sim_skill_at'] for r in rows)} of "
                f"{len(rows)} courses" if a.router else "")
        lines[3:3] = ["", f"Neo skill `{a.skill}`: it acts instead of the policy {where}, here {played} of "
                          f"{sum(r['ticks'] for r in rows)} ticks{same}."]
    for L, v in by_level.items():
        lines.append(f"| {L} | {v['n']} | {v['success']:.0%} | {v['sim_success']:.0%} |")
    lines += ["", f"Overall: {summary['success']:.0%} here, {summary['sim_success_same_courses']:.0%} in the simulator; "
              f"outcomes agree on {summary['outcome_agreement']:.0%} of courses.",
              f"Replaying the recorded actions in the simulator: largest position difference "
              f"{summary['replay_max_pos_err']:.2e} blocks; {summary['replay_exact_episodes']} of {len(errs)} episodes "
              f"within 1e-6 blocks on every tick."]
    if summary.get("assist", {}).get("planner_errors"):
        lines += ["", f"WARNING: degraded assist run: {summary['assist']['planner_errors']} planner requests failed. "
                  "Policy fallback outcomes are retained, but this is not a valid measurement of the configured assist."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
