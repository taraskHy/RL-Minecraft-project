"""Check the report guard and the shared layout for archived bot runs."""
import gzip
import subprocess

import pytest

from parkour import report as R
from scripts import archive_neo_routing_games, make_showcase_replays


def test_report_stops_without_the_training_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RUNS", tmp_path / "runs")  # a fresh clone has no runs/ at all
    out = tmp_path / "results"
    with pytest.raises(SystemExit, match=r"parkour\.result_tables"):
        R.main(["--out", str(out)])
    assert not out.exists()
    (tmp_path / "runs").mkdir()  # nor does another PC's runs/ hold the main run
    with pytest.raises(SystemExit, match="main-s0"):
        R.main(["--out", str(out)])
    assert not out.exists()
    R.archive(tmp_path / "copy")  # and archiving tolerates a missing runs/


def test_single_neo_report_separates_primary_and_pooled_results():
    root = R.ROOT / "results"
    section = "\n".join(R.neo_skill(root))
    assert section.index("265/320 (82.8%)") < section.index("1,104/1,280 (86.25%)")
    assert section in (root / "README.md").read_text(encoding="utf-8")


def test_level5_section_matches_published_runs(monkeypatch):
    root = R.ROOT / "results"
    monkeypatch.setattr(R, "RUNS", root / "runs")
    section = "\n".join(R.level5_recipe(root))
    assert "../docs/design.md#evaluation-protocol" in section
    assert section in (root / "README.md").read_text(encoding="utf-8")


def test_bot_archives_use_one_layout(monkeypatch, tmp_path):
    assert archive_neo_routing_games.OUT == R.ROOT / "results" / "games"
    runs = tmp_path / "runs"
    run = runs / "neo" / "live"
    run.mkdir(parents=True)
    for name in ("summary.json", "courses.json", "episodes.jsonl", "server.log", "summary.md"):
        (run / name).write_bytes(name.encode())

    monkeypatch.setattr(R, "RUNS", runs)
    R.archive(tmp_path / "all")
    monkeypatch.setattr(archive_neo_routing_games, "RUNS", runs)
    monkeypatch.setattr(archive_neo_routing_games, "OUT", tmp_path / "selected" / "games")
    archive_neo_routing_games.main([str(run)])

    for root in ("all", "selected"):
        dest = tmp_path / root / "games" / "neo__live"
        assert {f.name for f in dest.iterdir()} == {
            "summary.json", "courses.json", "episodes.jsonl.gz", "server.log.gz"
        }
        for f in dest.iterdir():
            data = gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes()
            assert data == (run / f.name.removesuffix(".gz")).read_bytes()


def test_showcase_uses_verified_recordings_only_for_missing_default(monkeypatch, tmp_path):
    def missing(*args):
        raise subprocess.CalledProcessError(128, args)

    monkeypatch.setattr(make_showcase_replays, "git", missing)
    recordings = make_showcase_replays.load_recordings(None, None)
    assert len(recordings["episodes"]) == 45
    assert recordings["data_commit"] == make_showcase_replays.EXPORT_COMMIT
    with pytest.raises(subprocess.CalledProcessError):
        make_showcase_replays.load_recordings(None, "explicit-ref")

    viewer = tmp_path / "showcase.html"
    monkeypatch.setattr(make_showcase_replays, "VIEWER", viewer)
    viewer.write_text('<script type="application/json" id="replay-data">{}</script>')
    with pytest.raises(SystemExit, match="recordings have changed"):
        make_showcase_replays.load_recordings(None, None)
