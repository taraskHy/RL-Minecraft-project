"""Check the report guard and the shared layout for archived bot runs."""
import gzip

import pytest

from parkour import report as R
from scripts import archive_neo_routing_games


def test_report_stops_without_the_training_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RUNS", tmp_path / "runs")  # a fresh clone has no runs/ at all
    out = tmp_path / "results"
    with pytest.raises(SystemExit, match="parkour.handoff"):
        R.main(["--out", str(out)])
    assert not out.exists()
    (tmp_path / "runs").mkdir()  # nor does another PC's runs/ hold the main run
    with pytest.raises(SystemExit, match="main-s0"):
        R.main(["--out", str(out)])
    assert not out.exists()
    R.archive(tmp_path / "copy")  # and archiving tolerates a missing runs/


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
