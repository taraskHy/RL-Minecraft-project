"""Print archived policy, training and bot results as Markdown.

    python -m parkour.result_tables
    python -m parkour.result_tables --check

Reads only the shipped results. No training directory, Git history or
third-party packages are required.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import re
from pathlib import Path

from .paths import ROOT

RESULTS = ROOT / "results"


def pct(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}"


def read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def obstacles_at(run_dir: Path, iteration) -> float | None:
    p = run_dir / "eval_obstacles_log.csv"
    if iteration is None or not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["iteration"]) == iteration:
                return float(r["success"])
    return None


def policy_lines(results: Path) -> list[str]:
    lines = ["### Shipped policies", "",
             "Simulator, held-out test sets (1,200 courses each), checkpoint picked on the validation family.", "",
             "| File | Checkpoint | Iteration | Validation | Test, standard | Test, obstacles |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name in ("final_policy", "final_policy_v1"):
        meta = read_json(results / f"{name}.json")["meta"]
        ckpt = meta["checkpoint"]
        run = results / "runs" / Path(ckpt.replace("\\", "/")).parent.parent.name
        best = read_json(run / "summary.json")["best"]
        it = best["iteration"]
        obst = obstacles_at(run, it)
        lines.append(f"| `results/{name}.pt` / `.json` | `{ckpt}` | {it} | "
                     f"{pct(best.get('validation_success'))} | {pct(best.get('test_success'))} | {pct(obst)} |")
    return lines + [""]


def runs_lines(results: Path) -> list[str]:
    lines = ["### Training runs (`results/runs/*/summary.json`)", "",
             "Validation selects the checkpoint (`best.pt`). Earlier runs lack a validation score. "
             "Compare scores only on matching course sets. Standard runs cover levels 0–5. "
             "Advanced runs add levels 6–8 and extra runs use the levels in each run's config.", "",
             "| Run | Last iteration | Game ticks (B) | Picked: iteration | validation | test | Last: test | "
             "Last: obstacles |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in sorted((results / "runs").glob("*/summary.json")):
        s = read_json(p)
        best = s.get("best") or {}
        last = s.get("last_eval") or {}
        obst = (last.get("obstacles") or {}).get("success")
        ticks = f"{s['env_steps'] / 1e9:.2f}" if "env_steps" in s else "-"
        it = best.get("iteration")
        lines.append(f"| `{p.parent.name}` | {s.get('iteration', '-')} | {ticks} | {it if it is not None else '-'} | "
                     f"{pct(best.get('validation_success'))} | {pct(best.get('test_success'))} | "
                     f"{pct(last.get('success'))} | {pct(obst)} |")
    return lines + [""]


def short_path(ckpt: str) -> str:
    """A checkpoint path relative to the repository, whichever PC wrote it."""
    ckpt = ckpt.replace("\\", "/")
    return "runs/" + ckpt.split("/runs/", 1)[1] if "/runs/" in ckpt else ckpt


def games_lines(results: Path) -> list[str]:
    lines = ["### Games played by the bot (`results/games/*/summary.json`)", "",
             "| Folder | Where | Checkpoint | Completed | Simulator, same courses | Same outcome |",
             "| --- | --- | --- | --- | --- | --- |"]
    for p in sorted((results / "games").glob("*/summary.json")):
        s = read_json(p)
        n = s.get("courses")
        done = round(s["success"] * n) if n and s.get("success") is not None else None
        label = f"`{p.parent.name}`"
        if s.get("assist", {}).get("planner_errors"):
            label += f" (degraded assist: {s['assist']['planner_errors']} planner errors)"
        lines.append(f"| {label} | {s.get('mode', '-')} | `{short_path(s.get('checkpoint', '-'))}` | "
                     f"{f'{done}/{n}' if done is not None else '-'} | {pct(s.get('sim_success_same_courses'))} | "
                     f"{pct(s.get('outcome_agreement'))} |")
    return lines + [""]


def missing_summaries(results: Path) -> list[str]:
    """Every game and evaluated run needs a summary. Early training-only logs lack one."""
    games = {p for p in (results / "games").iterdir() if p.is_dir()}
    runs = {p.parent for p in (results / "runs").glob("*/eval*log.csv")}
    return [p.relative_to(results).as_posix() for p in sorted(games | runs)
            if not (p / "summary.json").is_file()]


def unindexed(results: Path) -> list[str]:
    """Entries of results/ that results/DATA.md does not name (by path, name or a `*` pattern)."""
    index = results / "DATA.md"
    # Match inline filenames without pairing a command fence with the next entry.
    tokens = {t.strip() for t in re.findall(r"`([^`\n]+)`", index.read_text(encoding="utf-8"))}
    patterns = [t for t in tokens if "*" in t]

    def named(rel: str) -> bool:
        name = rel.rstrip("/").split("/")[-1]
        keys = {rel, rel.rstrip("/"), f"results/{rel}", f"results/{rel.rstrip('/')}", name}
        return bool(keys & tokens) or any(fnmatch.fnmatch(name, pat) for pat in patterns)

    missing = []
    for entry in sorted(results.iterdir()):
        if entry.name in ("runs", "README.md", "DATA.md"):  # runs/ is indexed as results/runs/NAME/
            continue
        if entry.is_file():
            if not named(entry.name):
                missing.append(f"`{entry.name}`")
        elif entry.name == "games":
            missing += [f"`games/{g.name}/`" for g in sorted(entry.iterdir()) if g.is_dir() and not named(g.name)]
        elif not named(entry.name + "/"):
            n = sum(1 for f in entry.rglob("*") if f.is_file())
            missing.append(f"`{entry.name}/` ({n} file{'' if n == 1 else 's'})")
        else:
            missing += [f"`{entry.name}/{f.name}`" for f in sorted(entry.iterdir()) if f.is_file() and not named(f.name)]
    return missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="check the tables and data index without printing them")
    args = parser.parse_args(argv)
    try:
        tables = policy_lines(RESULTS) + runs_lines(RESULTS) + games_lines(RESULTS)
        if args.check:
            # Check that tables load, expected summaries exist and DATA.md covers the archive.
            # This reads saved scores without evaluating policies.
            incomplete = missing_summaries(RESULTS)
            if incomplete:
                raise SystemExit("Missing summary.json in " + ", ".join(incomplete))
            missing = unindexed(RESULTS)
            if missing:
                raise SystemExit("Missing from results/DATA.md: " + ", ".join(missing))
            print("Result tables loaded and data index checked.")
        else:
            print("\n".join(tables))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Cannot read archived results: {error}") from error


if __name__ == "__main__":
    main()
