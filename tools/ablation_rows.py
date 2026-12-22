"""Official-subset numbers for the single-checkpoint rows of the ablation table. Read-only.

    bash slurm/ablation_rows.sh            # on Aire, login node

Rows 2 and 4 are the ones to fill, plus the three two-seed caption-table arms that only have
full-frame numbers. Rows 1 and 3 are already published in
docs/RESULTS_20261011_ABLATION_CAPTION_DATA.md and are recomputed here as a check on the
frame list and the files. Every test result found is printed, with its step and prompt; the
script does not pick one. A root that cannot be read is reported, because an unreadable
directory on Aire looks the same as an empty one.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METRICS = ("abs_rel", "rmse", "a1")
ENVS = ("test_day", "test_night", "test_rain")
RUNS = {  # ablation row -> training run
    1: "sd2_nocap_s43",
    2: "sd2_cap_s43",
    3: "sd2_cap_pct_logtn_s43",
    4: "sd2_cap_pct_logtn_img_l0100_s43",
    # caption table, log line, two seeds (docs/RESULTS_20260921_LOG_LINE.md, full-frame only so far;
    # seed 42 selected s16000, seed 43 s18000; caption seed 43 is row 3 above)
    "caption s42": "sd2_cap_pct_logtn",  # seed 42 runs carry no suffix
    "no caption s42": "sd2_nocap_pct_logtn",
    "no caption s43": "sd2_nocap_pct_logtn_s43",
}
KNOWN = {  # (row, env) -> step, official-subset AbsRel / RMSE / a1 already on record
    (1, "test_day"): (20000, .08260, 3.85975, .92163),
    (1, "test_night"): (20000, .08832, 3.81006, .92027),
    (1, "test_rain"): (20000, .10751, 4.63895, .87531),
    (3, "test_day"): (18000, .07368, 2.9240, .94530),
    (3, "test_night"): (18000, .07626, 2.6393, .94820),
    (3, "test_rain"): (18000, .09654, 3.5378, .90985),
}
TOLERANCE = (1e-4, 1e-3, 1e-4)


def test_results(root: Path, run: str) -> list[tuple[int, str, Path]]:
    """(step, prompt, per-sample CSV) of every test evaluation of exactly this run."""
    pattern = re.compile(re.escape(run) + r"_test_[0-9a-f]{8}_s(\d+)_(\w+)")
    found = []
    for name in sorted(os.listdir(root)):
        match = pattern.fullmatch(name)
        if match:
            found += [(int(match[1]), match[2], path)
                      for path in sorted((root / name).glob("eval_*_per_sample.csv"))]
    return found


def val_curve(root: Path, run: str) -> dict[tuple[str, str], dict[int, float]]:
    """(prompt, alignment) -> {step: mean AbsRel over all val frames} for this run's val results."""
    # newer: <run>_val_<hash>_stride4_<prompt>_s<step>; older: <run>_val_<hash>_s<step> (arm's own prompt)
    pattern = re.compile(re.escape(run) + r"_val_[0-9a-f]{8}(?:_stride\d+_(\w+))?_s(\d+)")
    own = "empty" if "nocap" in run else "correct"
    curves: dict[tuple[str, str], dict[int, float]] = {}
    for name in sorted(os.listdir(root)):
        match = pattern.fullmatch(name)
        if not match:
            continue
        for path in sorted((root / name).glob("eval_*_per_sample.csv")):
            with path.open(encoding="utf-8") as handle:
                values = [float(r["abs_rel"]) for r in csv.DictReader(handle)]
            space = path.name.removeprefix("eval_eval").removesuffix("_per_sample.csv").strip("_") or "raw"
            if values:
                curves.setdefault((match[1] or own, space), {})[int(match[2])] = st.mean(values)
    return curves


def score(path: Path, official: dict[str, set[str]]) -> tuple[str, int, tuple[float, ...]]:
    """Which test condition the file covers, frames used, and their mean metrics."""
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError(f"{path}: duplicate frame ids")
    env = max(official, key=lambda name: len(ids & official[name]))
    subset = [row for row in rows if row["id"] in official[env]]
    if not subset:
        raise ValueError(f"{path}: no official test frame")
    return env, len(subset), tuple(st.mean(float(r[m]) for r in subset) for m in METRICS)


def verdict(row: int, env: str, step: int, prompt: str, values) -> str:
    known = KNOWN.get((row, env))
    if known is None or known[0] != step or prompt != ("empty" if row == 1 else "correct"):
        return ""
    same = all(abs(a - b) <= t for a, b, t in zip(values, known[1:], TOLERANCE))
    return "matches record" if same else f"!! DIFFERS from record {known[1:]}"


def report(roots: list[Path], official: dict[str, set[str]]) -> int:
    readable, status = [], 0
    for root in roots:
        try:
            os.listdir(root)
            readable.append(root)
        except OSError as error:
            print(f"[root] cannot read {root}: {error.strerror}")
    for row, run in RUNS.items():
        print(f"\n=== {'row ' if isinstance(row, int) else ''}{row}: {run}")
        seen, covered = set(), set()
        for root in readable:
            for step, prompt, path in test_results(root, run):
                try:
                    env, count, values = score(path, official)
                except (OSError, ValueError, KeyError) as error:
                    print(f"  !! skipped {path}: {error}")
                    continue
                key = (env, step, prompt, path.name, values)
                if key in seen:  # the same result copied between accounts
                    continue
                seen.add(key)
                covered.add(env)
                note = verdict(row, env, step, prompt, values)
                status |= note.startswith("!!")
                space = path.name.removeprefix("eval_eval").removesuffix("_per_sample.csv").strip("_")
                print(f"  {env:<10} s{step:<6} {prompt:<8} {values[0]:.7f} / {values[1]:.6f} / {values[2]:.7f}"
                      f"  ({count}/{len(official[env])} frames, {space or 'raw'})  {note}")
        prompt = "empty" if "nocap" in run else "correct"
        shown = False
        for root in readable:
            for (p_name, space), curve in val_curve(root, run).items():
                if p_name != prompt or len(curve) < 2:
                    continue
                best = min(curve, key=curve.get)
                print(f"  val ({prompt}, {space}): " + "  ".join(
                    f"s{k} {v:.5f}{'*' if k == best else ''}" for k, v in sorted(curve.items()))
                    + f"   -> lowest AbsRel at s{best}")
                shown = True
        if not shown:  # val kept under another name or elsewhere: show what exists, so it can be traced
            for root in readable + [r.parent / "iris_ms2" for r in readable]:
                try:
                    other = [n for n in sorted(os.listdir(root))
                             if n.startswith(run + "_") and "_test_" not in n]
                except OSError:
                    continue
                if other:
                    print(f"  no val curve; other entries in {root} ({len(other)}): {', '.join(other[:6])}")
        if covered != set(ENVS):
            print(f"  missing: {', '.join(e for e in ENVS if e not in covered)}")
            for root in readable:
                val = [n for n in sorted(os.listdir(root)) if n.startswith(run + "_val_")]
                train = root.parent / "iris_ms2" / run
                try:
                    weights = sorted(p.name for p in train.glob("checkpoint-*"))
                except OSError:
                    weights = []
                if val or weights:
                    print(f"  {root.parent}: {len(val)} val result(s) {val[:3]}, checkpoints {weights}")
    return int(status)


STAGES = {  # final-model rows: decoder experiment -> its two tested stages
    "iris_l100_avg_decoder_v1": {"start": "row 5 (averaged, caption)", "selected": "row 6 (final, caption)"},
    "iris_l100_nocap_avg_decoder_v1": {"start": "averaged, empty caption", "selected": "row 7 (final, empty caption)"},
}


def stage_rows(base: Path, official: dict[str, set[str]]) -> None:
    """Rows 5-7 straight from the per-frame CSVs the stage tests wrote, official subset, unrounded."""
    for experiment, stages in STAGES.items():
        runs = [r for r in sorted((base / experiment).glob("run_*"))
                if (r / "train" / "test_selected_v1").is_dir()]
        print(f"\n=== {experiment}: {len(runs)} tested run(s) {[r.name for r in runs]}")
        for run in runs:
            for stage, label in stages.items():
                for cond in ("day", "night", "rain"):
                    path = run / "train" / f"test_{stage}_v1" / cond / "frame_frames.csv"
                    if not path.is_file():
                        print(f"  {label:<30} {cond:<5} missing {path}")
                        continue
                    env, count, v = score(path, official)
                    print(f"  {label:<30} {env:<10} {v[0]:.7f} / {v[1]:.6f} / {v[2]:.7f}  ({count}/{len(official[env])} frames)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ms2-root", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, nargs="+", required=True)
    parser.add_argument("--stage-base", type=Path, help="$IRIS_RUNS/outputs/lotus_line_v2, for rows 5-7")
    args = parser.parse_args()
    from tools.run_ms2_supdepth_baselines import official_frames
    print("[start] listing the official test frames ...", flush=True)
    official = {env: {f["id"] for f in official_frames(args.ms2_root, env, 10)} for env in ENVS}
    print(f"[start] {', '.join(f'{e} {len(v)}' for e, v in official.items())}; scanning results "
          "(reads every per-frame CSV, can take a few minutes)", flush=True)
    status = report(args.eval_root, official)
    if args.stage_base:
        stage_rows(args.stage_base, official)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
