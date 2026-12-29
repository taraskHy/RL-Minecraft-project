"""Fine-tune a neo policy with planner labels from its own arrival states.

    python scripts/neo_pipeline.py --start runs/advanced-g995/checkpoints/best.pt --name neo995 [--rounds 3]

Each round collects labels on training courses with --expert assist and
--prior 0.5, then uses all rounds' pairs for PPO with behaviour cloning.
Standing-start demonstrations are included if runs/neo_demos_train.json
exists. Continue only if best.pt improves on the 218 validation courses
(family 2). Scores go to runs/{name}_validation.jsonl. Evaluate the final
choice separately on family 1 and with parkour.jumpeval --advanced.

--dry-run prints commands. --smoke uses small CPU runs under runs/.
Keep smoke runs separate from report inputs. --gaming limits GPU use
and CPU threads. Run scripts/gpu_watchdog.py for thermal protection.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAMING = ["--gpu-mem-fraction", "0.75", "--gpu-duty", "0.9", "--threads", "8"]
TRAIN = ["--advanced", "--obstacle-prob", "0.3", "--gamma", "0.995", "--reward-stall", "5", "--bc-coef", "0.3",
         "--wide-neo", "--lr", "3e-4", "--lr-max", "3e-4"]
DEMOS = ROOT / "runs" / "neo_demos_train.json"


def run(cmd: list, dry: bool) -> None:
    words = [str(c) for c in cmd]  # printed so that it pastes into the shell this runs in (cmd.exe on the PC)
    print("> " + (subprocess.list2cmdline(words) if os.name == "nt" else " ".join(shlex.quote(w) for w in words)), flush=True)
    if not dry:
        subprocess.run([str(c) for c in cmd], check=True, cwd=str(ROOT))


def score(checkpoint: Path, tag: str, out: Path, a) -> int:
    """Validation neo courses (family 2) the checkpoint completes alone."""
    cmd = [sys.executable, "-m", "parkour.neo_assist", "--off", "--set", "official", "--family", "2",
           "--checkpoint", checkpoint, "--tag", tag, "--out", out]
    if a.smoke:
        cmd += ["--courses", "4"]
    run(cmd, a.dry_run)
    if a.dry_run:
        return 0
    return json.loads(out.read_text().splitlines()[-1])["completed"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="checkpoint of round 0 (an advanced-level policy)")
    ap.add_argument("--name", required=True, help="prefix of the runs and pair files")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=500, help="training iterations per round")
    ap.add_argument("--gaming", action="store_true", help="limit GPU memory to 75%, GPU duty to 90% and CPU threads to 8")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny settings: checks that the chain runs (CPU)")
    a = ap.parse_args()
    runs = ROOT / "runs"
    scores = runs / f"{a.name}_validation.jsonl"
    taken = [p for p in [scores] + [x for r in range(1, a.rounds + 1) for x in (runs / f"{a.name}-r{r}", runs / f"{a.name}_r{r}.pt")]
             if p.exists()]
    if taken and not a.dry_run:  # parkour.train would continue an existing run directory and overwrite its checkpoints
        raise SystemExit(f"--name {a.name} is taken (runs are never overwritten): {', '.join(str(p) for p in taken)}")
    cur = Path(a.start).resolve()
    best = score(cur, f"{a.name} round 0 (start)", scores, a)
    print(json.dumps({"round": 0, "checkpoint": str(cur), "validation_completed": best}), flush=True)
    pairs = []
    for r in range(1, a.rounds + 1):
        pair_file = runs / f"{a.name}_r{r}.pt"
        collect = [sys.executable, "-m", "parkour.neo_dagger", "--checkpoint", cur, "--out", pair_file, "--prior", "0.5",
                   "--expert", "assist", "--seed", str(r)]
        if a.smoke:
            collect += ["--courses", "8", "--samples", "256", "--iterations", "8", "--keep", "1"]
        run(collect, a.dry_run)
        if not a.dry_run:
            import torch
            n = int(torch.load(pair_file, weights_only=False)["obs"].shape[0])
            if n == 0:
                print(json.dumps({"stopped": f"round {r}: the search found no landing, so there is nothing to imitate",
                                  "chosen": str(cur)}), flush=True)
                return
        pairs.append(pair_file)
        name = f"{a.name}-r{r}"
        train = [sys.executable, "-m", "parkour.train", "--run", name, "--init-from", cur, *TRAIN,
                 "--bc-pairs", ",".join(str(p) for p in pairs), "--iterations", str(a.iterations)]
        if DEMOS.exists():
            train += ["--demos", DEMOS, "--demo-courses", "1024", "--demo-level", "6"]
        if a.gaming:
            train += GAMING
        if a.smoke:
            train += ["--device", "cpu", "--iterations", "2", "--num-envs", "256", "--rollout", "8", "--epochs", "1", "--eval-every", "1",
                      "--eval-per-level", "4", "--val-per-level", "4", "--pool-size", "256"]
        run(train, a.dry_run)
        ck = runs / name / "checkpoints" / "best.pt"
        got = score(ck, f"{name} best", scores, a)
        print(json.dumps({"round": r, "checkpoint": str(ck), "validation_completed": got, "previous": best}), flush=True)
        if not a.dry_run and got <= best:
            print(json.dumps({"stopped": f"round {r} did not beat {cur} on validation", "chosen": str(cur)}), flush=True)
            return
        cur, best = ck.resolve(), got
    print(json.dumps({"chosen": str(cur), "validation_completed": best}), flush=True)


if __name__ == "__main__":
    main()
