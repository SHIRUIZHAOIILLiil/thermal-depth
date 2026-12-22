import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools import final_caption_showcase as show


def write_csv(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(("id", "abs_rel", "rmse"))
        for key, value in values.items():
            w.writerow((key, value, 1.0))


class FinalShowcaseTest(unittest.TestCase):
    def test_pick_keeps_rule_gap_and_official_subset(self):
        cap = {"s_000100": .05, "s_000200": .05, "s_000900": .06, "s_001500": .01, "t_000100": .07}
        nocap = {"s_000100": .15, "s_000200": .14, "s_000900": .10, "s_001500": .50, "t_000100": .08}
        subset = {"s_000100", "s_000200", "s_000900", "t_000100"}  # s_001500 is not official
        picked, gains, common = show.pick(cap, nocap, subset, 3, 300)
        self.assertEqual(picked, ["s_000100", "s_000900", "t_000100"])  # s_000200 too close to s_000100
        self.assertEqual(len(common), 4)
        self.assertAlmostEqual(gains["s_000100"], .10)

    def test_find_run_needs_exactly_one_fully_tested_run(self):
        with tempfile.TemporaryDirectory() as base:
            base = Path(base)
            exp = base / show.EXPERIMENTS["cap"]
            for c in ("day", "night", "rain"):
                write_csv(exp / "run_good" / "train" / "test_selected_v1" / c / "frame_frames.csv", {})
            write_csv(exp / "run_smoke" / "train" / "test_selected_v1" / "day" / "frame_frames.csv", {})
            self.assertEqual(show.find_run(base, "cap").name, "run_good")
            with self.assertRaises(SystemExit):
                show.find_run(base, "nocap")

    def test_rank_writes_bundle_with_captions_and_inputs(self):
        from tools.test_da2_fixed import TESTS
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, manifests, out = tmp / "ms2", tmp / "man", tmp / "out"
            manifests.mkdir()
            runs, official = {}, {}
            for arm in ("cap", "nocap"):
                runs[arm] = tmp / arm
            for cond, test in show.CONDITIONS.items():
                seq = f"2021-08-06-00-00-{len(official):02d}"
                ids = [f"{seq}_{k:06d}" for k in (10, 400, 800)]
                official[test] = set(ids)
                rows = []
                for fid in ids:
                    stem = fid.rsplit("_", 1)[1]
                    for kind in ("thr/img_left", "thr/depth_filtered"):
                        path = data / ("sync_data" if "img" in kind else "proj_depth") / f"_{seq}" / kind / f"{stem}.png"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(kind.encode())
                    rows.append(dict(id=fid, caption=f"caption {fid}",
                                     thermal_path=f"sync_data/_{seq}/thr/img_left/{stem}.png",
                                     thermal_depth_path=f"proj_depth/_{seq}/thr/depth_filtered/{stem}.png"))
                (manifests / f"ms2_test_{TESTS[test][0]}_thermalcap_20260821.jsonl").write_text(
                    "\n" + "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                for arm, base in ((("cap", .05)), ("nocap", .08)):
                    write_csv(runs[arm] / "train" / "test_selected_v1" / test / "frame_frames.csv",
                              {fid: base + i / 100 for i, fid in enumerate(ids)})
            args = SimpleNamespace(out=out, data_root=data, manifests=manifests, per_condition=2, min_gap=300)
            chosen = show.rank(args, runs, lambda test: official[test])
            self.assertEqual(set(chosen), {"day", "night", "rainy"})
            self.assertTrue(all(len(v) == 2 for v in chosen.values()))
            frames = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(len(frames), 6)
            self.assertTrue(all(f["caption"] == f"caption {f['id']}" for f in frames))
            first = frames[0]
            self.assertTrue((out / "inputs" / f"{first['condition']}_{first['id']}_thermal.png").is_file())
            self.assertTrue((out / "inputs" / f"{first['condition']}_{first['id']}_gt.png").is_file())
            text = (out / "rank_rainy.txt").read_text()
            self.assertIn("mean gain (nocap - cap AbsRel) +0.03000", text)
            self.assertIn(chosen["rainy"][0], text)


if __name__ == "__main__":
    unittest.main()
