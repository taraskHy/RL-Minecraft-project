"""Copy selected bot runs into results/games/NAME using the same layout as parkour.report.

    python scripts/archive_neo_routing_games.py runs/NAME [runs/NAME ...]

Copy courses.json and summary.json unchanged. Compress episodes.jsonl and
server.log with mtime 0 so identical records produce identical archives.
"""
import gzip
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "results" / "games"
GAME_FILES = ("courses.json", "summary.json")  # parkour.report.GAME_FILES


def main(argv):
    for arg in argv:
        run = Path(arg).resolve()
        if not (run / "episodes.jsonl").exists() or not (run / "summary.json").exists():
            raise SystemExit(f"{run}: not a finished bot run (no episodes.jsonl or summary.json)")
        name = "__".join(run.relative_to(RUNS).parts) if RUNS in run.parents else run.name
        dst = OUT / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in GAME_FILES:
            if (run / f).exists():
                shutil.copy2(run / f, dst / f)
        for f in ("episodes.jsonl", "server.log"):
            if (run / f).exists():
                with open(run / f, "rb") as src, gzip.GzipFile(dst / (f + ".gz"), "wb", compresslevel=9, mtime=0) as gz:
                    shutil.copyfileobj(src, gz)
        print(dst)


if __name__ == "__main__":
    main(sys.argv[1:])
