"""Reproduce the final policy's headline simulator numbers from the weights in Git.

    python scripts/reproduce_final_policy.py                       # both test sets, 200 courses per level
    python scripts/reproduce_final_policy.py --per-level 20        # a quick check (a smaller subset)
    python scripts/reproduce_final_policy.py --checkpoint results/final_policy_v1.pt

Loads ``results/final_policy.pt`` (``obstacles-g995``, iteration 699, picked on validation) and plays one
deterministic episode on every course of the two held-out test sets of the README's results table: standard
(family 1) and obstacles (family 4, 50% obstacle chance per jump), levels 0-5, 200 courses per level. The courses
come from ``parkour.train.held_out_courses`` with seeds ``[2026, family, level]``, so they are exactly the training
run's; the evaluation is ``parkour.train.evaluate`` (argmax actions, stall 200, at most 4,000 ticks). It prints the
success rates next to the reported ones (98.4% standard, 95.2% obstacles). Uses the GPU when there is one; on a CPU
the full run takes tens of minutes. ``--out`` writes the full result as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parkour import courses as C  # noqa: E402
from parkour.live import load_model  # noqa: E402
from parkour.train import (OBSTACLE_TEST_FAMILY, TEST_SEED_FAMILY, TrainConfig,  # noqa: E402
                           evaluate_course_batches, held_out_courses, obstacle_courses)

# The numbers reported for each shipped checkpoint (results/README.md, "Final policy: discount 0.995"),
# in percent, measured in the simulator on the full 200-per-level test sets.
REPORTED = {
    "final_policy.pt": {"standard": 98.4, "standard_L5": 93.5, "obstacles": 95.2, "obstacles_L5": 81.0},
    "final_policy_v1.pt": {"standard": 97.1, "standard_L5": 90.5, "obstacles": 93.6, "obstacles_L5": 75.5},
}


def main(argv=None) -> dict:
    defaults = TrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(ROOT / "results" / "final_policy.pt"))
    ap.add_argument("--per-level", type=int, default=defaults.eval_per_level,
                    help="test courses per difficulty level (the report uses 200)")
    ap.add_argument("--batch-size", type=int, default=600, help="courses simulated at once (memory bound)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="", help="optional JSON file for the full result")
    a = ap.parse_args(argv)

    torch.manual_seed(0)  # evaluation is deterministic (argmax actions); fixed anyway for safety
    model = load_model(Path(a.checkpoint), a.device)
    levels = C.load_levels()  # the six standard difficulty levels (configs/jump_levels.json)
    sets = {
        "standard": held_out_courses(levels, a.per_level, defaults.eval_jumps, family=TEST_SEED_FAMILY),
        "obstacles": obstacle_courses(levels, a.per_level, defaults.eval_jumps),  # family OBSTACLE_TEST_FAMILY
    }
    print(f"checkpoint {a.checkpoint} on {a.device}; test families {TEST_SEED_FAMILY} and {OBSTACLE_TEST_FAMILY}, "
          f"{a.per_level} courses per level x {len(levels)} levels", flush=True)

    result = {"checkpoint": a.checkpoint, "per_level": a.per_level, "where": "simulator", "sets": {}}
    for name, courses in sets.items():
        t0 = time.time()
        r = evaluate_course_batches(model, courses, a.device, defaults.stall_ticks, a.batch_size)
        result["sets"][name] = r
        levels_txt = "  ".join(f"L{L} {100 * v['success']:.1f}" for L, v in sorted(r["per_level"].items()))
        print(f"{name:9s} {100 * r['success']:5.1f}%   ({levels_txt})   {time.time() - t0:.0f} s", flush=True)

    reported = REPORTED.get(Path(a.checkpoint).name)
    if reported:
        got = {k: 100 * result["sets"][k]["success"] for k in sets}
        got.update({k + "_L5": 100 * result["sets"][k]["per_level"][5]["success"] for k in sets})
        print("reported (200 per level):  " + ", ".join(f"{k} {v}" for k, v in reported.items()))
        print("reproduced:                " + ", ".join(f"{k} {got[k]:.1f}" for k in reported))
        result["reported"] = reported
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
