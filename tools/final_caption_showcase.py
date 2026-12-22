"""Caption showcase on the final model: the old figure's frame rule, re-applied, then fresh panels.

Replaces the step-18000 latent-only showcase (slurm/caption_showcase.sbatch) with the two final
arms of docs/SD2_L100_POSTHOC_V1.md -- upper 98% recipe + 12k-20k averaging + the decoder step
selected on validation -- captioned and empty-caption.

rank   (CPU) the rule of tools/caption_showcase_rank.py, unchanged: official subset, both arms
       scored under their own prompt, read from the per-frame CSVs their single test run wrote;
       ranked by empty minus captioned AbsRel; greedy, one frame per 300-frame stretch; top 8.
       Writes rank_<cond>.txt (first line: frames, mean gain), frames.jsonl (with captions) and
       copies thermal + GT into inputs/.
infer  (GPU) runs both arms on the ranked frames only, through the same deployed path as the
       test (eval_stage_decoder.build, full-manifest line numbers so the noise seeds match), and
       saves <arm>/raw_predictions/<id>.npy. Each frame's AbsRel must equal its test CSV value,
       else the panels would not be the table's model; mismatches are listed and exit non-zero.

The bundle has the layout tools/render_caption_figure.py reads. This is a best-case selection:
the figure caption must state the rule and the mean gain from rank_<cond>.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONDITIONS = {"day": "day", "night": "night", "rainy": "rain"}  # bundle name -> test name
EXPERIMENTS = {"cap": "iris_l100_avg_decoder_v1", "nocap": "iris_l100_nocap_avg_decoder_v1"}
PROMPTS = {"cap": "frame", "nocap": "empty"}
TOLERANCE = 2e-4


def find_run(base: Path, arm: str) -> Path:
    """The one decoder run of this arm whose selected stage was tested on all three conditions."""
    runs = [run for run in sorted((base / EXPERIMENTS[arm]).glob("run_*"))
            if all((run / "train" / "test_selected_v1" / c / "frame_frames.csv").is_file()
                   for c in CONDITIONS.values())]
    if len(runs) != 1:
        raise SystemExit(f"!! {arm}: expected one fully tested run under {base / EXPERIMENTS[arm]}, found {runs}")
    return runs[0]


def per_frame(run: Path, test: str) -> dict[str, float]:
    with (run / "train" / "test_selected_v1" / test / "frame_frames.csv").open(newline="", encoding="utf-8") as h:
        return {row["id"]: float(row["abs_rel"]) for row in csv.DictReader(h)}


def pick(cap: dict, nocap: dict, subset: set, count: int, gap: int) -> tuple[list[str], dict, list[str]]:
    common = sorted(subset & cap.keys() & nocap.keys())
    gains = {i: nocap[i] - cap[i] for i in common}
    picked: list[str] = []
    for fid in sorted(common, key=lambda i: -gains[i]):
        seq, stem = fid.rsplit("_", 1)
        if any(p.rsplit("_", 1)[0] == seq and abs(int(p.rsplit("_", 1)[1]) - int(stem)) < gap for p in picked):
            continue
        picked.append(fid)
        if len(picked) == count:
            break
    return picked, gains, common


def rank(args, runs: dict[str, Path], official) -> dict[str, list[str]]:
    from ms2_eval.io import load_manifest
    from tools.test_da2_fixed import TESTS

    (args.out / "inputs").mkdir(parents=True, exist_ok=True)
    chosen, rows = {}, []
    for cond, test in CONDITIONS.items():
        cap, nocap = per_frame(runs["cap"], test), per_frame(runs["nocap"], test)
        picked, gains, common = pick(cap, nocap, official(test), args.per_condition, args.min_gap)
        lines = [f"{cond}: official frames scored by both arms {len(common)}; "
                 f"mean gain (nocap - cap AbsRel) {statistics.fmean(gains.values()):+.5f}",
                 f"{'rank':>4s} {'frame':28s} {'nocap':>8s} {'cap':>8s} {'gain':>8s}"]
        lines += [f"{k:4d} {fid:28s} {nocap[fid]:8.4f} {cap[fid]:8.4f} {gains[fid]:+8.4f}"
                  for k, fid in enumerate(picked, 1)]
        (args.out / f"rank_{cond}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines) + "\n", flush=True)
        samples, _ = load_manifest(args.manifests / f"ms2_test_{TESTS[test][0]}_thermalcap_20260821.jsonl",
                                   args.data_root, allow_legacy_depth_path=True)
        found = {s.sample_id: s for s in samples if s.sample_id in picked}
        if len(found) != len(picked):
            raise SystemExit(f"!! {cond}: {len(found)} of {len(picked)} ranked frames in the test manifest")
        for k, fid in enumerate(picked, 1):
            s = found[fid]
            shutil.copy2(s.thermal_path, args.out / "inputs" / f"{cond}_{fid}_thermal.png")
            shutil.copy2(s.thermal_gt_path, args.out / "inputs" / f"{cond}_{fid}_gt.png")
            rows.append(dict(id=fid, condition=cond, rank=k, nocap_abs_rel=nocap[fid], cap_abs_rel=cap[fid],
                             caption=s.caption))
        chosen[cond] = picked
    (args.out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return chosen


def infer(args, runs: dict[str, Path], chosen: dict[str, list[str]]) -> int:
    import numpy as np
    import torch
    from ms2_eval.io import load_manifest
    from ms2_eval.official_protocol import evaluate_sample
    from tools import eval_stage_decoder as stage
    from tools.test_da2_fixed import TESTS

    os.environ.update(IRIS_THERMAL_STRETCH="percentile", IRIS_TEXT_PADDING="legacy", IRIS_DECODE_CLAMP="0")
    bad, report = 0, []
    for arm, run in runs.items():
        contract, _, step, decoder = stage.selection(run, "selected")
        if stage.prompt_arm(contract) != PROMPTS[arm]:
            raise SystemExit(f"!! {run} has prompt arm {stage.prompt_arm(contract)}, expected {PROMPTS[arm]}")
        model, recipe = stage.build(contract, decoder)
        folder = args.out / arm / "raw_predictions"
        folder.mkdir(parents=True, exist_ok=True)
        for cond, test in CONDITIONS.items():
            reference = per_frame(run, test)
            samples, _ = load_manifest(args.manifests / f"ms2_test_{TESTS[test][0]}_thermalcap_20260821.jsonl",
                                       args.data_root, allow_legacy_depth_path=True)
            picked = [s for s in samples if s.sample_id in chosen[cond]]
            for ident, raw, gt in stage.pilot.iris.predict_samples(model, picked, PROMPTS[arm], recipe):
                np.save(folder / f"{ident}.npy", np.asarray(raw, np.float32))
                got = evaluate_sample(raw, gt, align="ssi_log", min_depth=.001, max_depth=80.)["abs_rel"]
                ok = abs(got - reference[ident]) <= TOLERANCE
                bad += not ok
                report.append(f"{arm:5s} {cond:5s} {ident:28s} test {reference[ident]:.5f}  now {got:.5f}  "
                              f"{'ok' if ok else 'MISMATCH'}")
                print("[showcase]", report[-1], flush=True)
        print(f"[showcase] {arm}: decoder step {step}, run {run}", flush=True)
        del model
        torch.cuda.empty_cache()
    report.append(f"{'all frames match their test values' if not bad else f'{bad} frames differ'}")
    (args.out / "selfcheck.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("[showcase]", report[-1], flush=True)
    return 1 if bad else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-base", type=Path, required=True, help="$IRIS_RUNS/outputs/lotus_line_v2")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-condition", type=int, default=8)
    p.add_argument("--min-gap", type=int, default=300)
    p.add_argument("--rank-only", action="store_true")
    args = p.parse_args()
    from tools.run_ms2_supdepth_baselines import official_frames

    runs = {arm: find_run(args.runs_base, arm) for arm in EXPERIMENTS}
    print("[showcase] runs:", {k: str(v) for k, v in runs.items()}, flush=True)
    chosen = rank(args, runs, lambda test: {f["id"] for f in official_frames(args.data_root, "test_" + test, 10)})
    return 0 if args.rank_only else infer(args, runs, chosen)


if __name__ == "__main__":
    raise SystemExit(main())
