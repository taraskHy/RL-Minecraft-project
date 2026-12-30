"""Check the archived tables without a training directory or Git checkout."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from parkour import result_tables as tables


class ResultTables(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def write_results(self):
        res = self.dir / "results"
        (res / "games" / "x-1").mkdir(parents=True)
        (res / "games" / "x-1" / "summary.json").write_text("{}")
        (res / "games" / "y-1").mkdir()
        (res / "games" / "y-1" / "summary.json").write_text(json.dumps(
            {"mode": "offline", "checkpoint": "C:\\pc\\repo\\runs\\a\\best.pt", "courses": 4, "success": 0.75}))
        (res / "sub").mkdir()
        (res / "sub" / "f.json").write_text("{}")
        (res / "a.json").write_text("{}")
        (res / "b.json").write_text("{}")
        (res / "DATA.md").write_text("Files: `a.json` and the `x-*` games.\n")
        return res

    def test_shipped_tables_and_index(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            tables.main([])
        rows = output.getvalue().splitlines()
        self.assertIn("| `results/final_policy.pt` / `.json` | `runs/obstacles-g995/checkpoints/best.pt` "
                      "| 699 | 97.6 | 98.4 | 95.2 |", rows)
        for folder, minimum in (("runs", 99), ("games", 114)):
            summaries = list((tables.RESULTS / folder).glob("*/summary.json"))
            self.assertGreaterEqual(len(summaries), minimum)
            for path in summaries:
                self.assertTrue(any(row.startswith(f"| `{path.parent.name}`") for row in rows), path)
        with contextlib.redirect_stdout(io.StringIO()):
            tables.main(["--check"])

    def test_check_flags_unindexed_files_without_changing_them(self):
        res = self.write_results()
        index = res / "DATA.md"
        original = index.read_bytes()
        with mock.patch.object(tables, "RESULTS", res), mock.patch.object(tables, "policy_lines", return_value=[]):
            with self.assertRaisesRegex(SystemExit, "b.json"):
                tables.main(["--check"])
        self.assertEqual(index.read_bytes(), original)
        self.assertFalse((res / "README.md").exists())

    def test_check_requires_summaries_for_games_and_evaluated_runs(self):
        res = self.write_results()
        (res / "games/x-1/summary.json").unlink()
        (res / "runs/main").mkdir(parents=True)
        (res / "runs/main/eval_val_log.csv").touch()
        (res / "runs/training-only").mkdir()
        (res / "runs/training-only/train_log.csv").touch()
        with mock.patch.object(tables, "RESULTS", res), mock.patch.object(tables, "policy_lines", return_value=[]):
            with self.assertRaisesRegex(SystemExit, "Missing summary.json in games/x-1, runs/main$"):
                tables.main(["--check"])

    def test_unreadable_summary_is_not_reported_as_a_blank_row(self):
        res = self.write_results()
        (res / "games/y-1/summary.json").write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            tables.games_lines(res)

    def test_unindexed_names_what_the_data_index_misses(self):
        missing = tables.unindexed(self.write_results())
        self.assertEqual(missing, ["`b.json`", "`games/y-1/`", "`sub/` (1 file)"])

    def test_command_block_does_not_hide_later_entries(self):
        res = self.write_results()
        with (res / "DATA.md").open("a") as index:
            index.write("```bash\npython -m parkour.neo_assist --help\n```\nSee `b.json` and `sub/`.\n")
        self.assertEqual(tables.unindexed(res), ["`games/y-1/`", "`sub/f.json`"])

    def test_checkpoint_paths_from_another_pc_are_shortened(self):
        self.assertEqual(tables.short_path("C:\\pc\\repo\\runs\\a\\best.pt"), "runs/a/best.pt")
        self.assertEqual(tables.short_path("results/final_policy.pt"), "results/final_policy.pt")
        rows = "\n".join(tables.games_lines(self.write_results()))
        self.assertIn("| `y-1` | offline | `runs/a/best.pt` | 3/4 |", rows)


if __name__ == "__main__":
    unittest.main()
