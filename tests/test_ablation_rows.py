import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from tools import ablation_rows as rows

OFFICIAL = {"test_day": {"d0", "d10"}, "test_night": {"n0"}, "test_rain": {"r0"}}


def write(root, name, values, tag="eval_eval_affine_invariant_log_space_per_sample.csv"):
    path = Path(root) / name / tag
    path.parent.mkdir(parents=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["id", "abs_rel", "rmse", "a1"])
        writer.writeheader()
        for key, value in values.items():
            writer.writerow(dict(id=key, abs_rel=value[0], rmse=value[1], a1=value[2]))
    return path


def run(roots):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        status = rows.report([Path(r) for r in roots], OFFICIAL)
    return status, out.getvalue()


class AblationRowsTest(unittest.TestCase):
    def test_only_official_frames_count_and_condition_is_detected(self):
        with tempfile.TemporaryDirectory() as root:
            path = write(root, "x", {"d0": (.1, 2, .9), "d10": (.3, 4, .7), "d5": (9, 9, 0)})
            env, count, values = rows.score(path, OFFICIAL)
        self.assertEqual((env, count), ("test_day", 2))
        for got, want in zip(values, (.2, 3, .8)):
            self.assertAlmostEqual(got, want)

    def test_similar_run_names_are_not_mixed(self):
        with tempfile.TemporaryDirectory() as root:
            write(root, "sd2_cap_s43_test_aaaaaaaa_s16000_correct", {"d0": (.1, 2, .9)})
            write(root, "sd2_cap_s43_val_aaaaaaaa_stride4_correct_s16000", {"d0": (.1, 2, .9)})
            write(root, "sd2_cap_s43_v2_test_aaaaaaaa_s16000_correct", {"d0": (.1, 2, .9)})
            found = rows.test_results(Path(root), "sd2_cap_s43")
        self.assertEqual([f[:2] for f in found], [(16000, "correct")])

    def test_record_check_passes_and_fails(self):
        good = {"n0": rows.KNOWN[(1, "test_night")][1:]}
        for values, status, text in ((good, 0, "matches record"), ({"n0": (.2, 3, .9)}, 1, "DIFFERS")):
            with tempfile.TemporaryDirectory() as root:
                write(root, "sd2_nocap_s43_test_273310de_s20000_empty", values)
                got, out = run([root])
            self.assertEqual(got, status)
            self.assertIn(text, out)

    def test_unreadable_root_and_missing_results_are_reported(self):
        with tempfile.TemporaryDirectory() as base:
            (Path(base) / "eval").mkdir()
            (Path(base) / "iris_ms2/sd2_cap_s43/checkpoint-16000").mkdir(parents=True)
            _, out = run([Path(base) / "eval", Path(base) / "absent"])
        self.assertIn("cannot read", out)
        self.assertIn("missing: test_day, test_night, test_rain", out)
        self.assertIn("checkpoint-16000", out)

    def test_copied_result_printed_once(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for root in (a, b):
                write(root, "sd2_cap_s43_test_aaaaaaaa_s16000_correct", {"r0": (.1, 2, .9)})
            _, out = run([a, b])
        self.assertEqual(out.count("s16000"), 1)

    def test_val_curve_marks_lowest_step(self):
        with tempfile.TemporaryDirectory() as root:
            for step, value in ((4000, .09), (8000, .08), (12000, .085)):
                write(root, f"sd2_cap_s43_val_aaaaaaaa_stride4_correct_s{step}", {"v0": (value, 3, .9)})
            write(root, "sd2_cap_s43_val_aaaaaaaa_stride4_empty_s4000", {"v0": (.01, 3, .9)})
            write(root, "sd2_cap_s43_test_aaaaaaaa_s8000_correct", {"d0": (.1, 2, .9)})
            _, out = run([root])
        self.assertIn("s8000 0.08000*", out)
        self.assertIn("lowest AbsRel at s8000", out)
        self.assertNotIn("0.01000", out)

    def test_other_entries_listed_when_no_val_curve(self):
        with tempfile.TemporaryDirectory() as root:
            write(root, "sd2_cap_s43_test_aaaaaaaa_s8000_correct", {"d0": (.1, 2, .9)})
            write(root, "sd2_cap_s43_valfull_s8000", {"v0": (.1, 2, .9)})
            _, out = run([root])
        self.assertIn("no val curve; other entries", out)
        self.assertIn("sd2_cap_s43_valfull_s8000", out)

    def test_older_val_naming_is_read(self):
        with tempfile.TemporaryDirectory() as root:
            for step, value in ((4000, .09), (8000, .08)):
                write(root, f"sd2_cap_s43_val_c26a5859_s{step}", {"v0": (value, 3, .9)})
            write(root, "sd2_cap_s43_test_aaaaaaaa_s8000_correct", {"d0": (.1, 2, .9)})
            _, out = run([root])
        self.assertIn("lowest AbsRel at s8000", out)

    def test_stage_rows_read_unrounded_official_means(self):
        with tempfile.TemporaryDirectory() as base:
            for cond, key in (("day", "d0"), ("night", "n0"), ("rain", "r0")):
                for stage in ("start", "selected"):
                    write(Path(base) / "iris_l100_avg_decoder_v1" / "run_ab" / "train" / f"test_{stage}_v1",
                          cond, {key: (.0880451, 3.1869, .9585501), "x9": (9, 9, 0)}, tag="frame_frames.csv")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rows.stage_rows(Path(base), OFFICIAL)
        text = out.getvalue()
        self.assertIn("row 6 (final, caption)", text)
        self.assertIn("0.0880451 / 3.186900 / 0.9585501", text)
        self.assertIn("0 tested run(s)", text)  # the empty-caption experiment is absent here


if __name__ == "__main__":
    unittest.main()
