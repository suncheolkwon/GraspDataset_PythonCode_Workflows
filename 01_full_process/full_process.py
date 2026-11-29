"""Build GRASP motion data or model videos, or verify registration against the release."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from stages.paths import (
    check_destination, products, publish, raw_directories, raw_path, select_trials,
)


STAGES = Path(__file__).resolve().parent / "stages"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path,
                   help="Parent containing the extracted Manus_data_GRASP and Motive_data_GRASP.")
    p.add_argument("--manus-dir", type=Path, help="Direct MANUS folder when using separate input paths.")
    p.add_argument("--motive-dir", type=Path, help="Direct Motive folder when using separate input paths.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path, help="Where to create the selected products.")
    mode.add_argument("--verify-registered", type=Path, metavar="REFERENCE_DIR",
                      help="Recompute registration in memory and compare with the extracted registered tier.")
    p.add_argument("--workers", type=int, help="Parallel verification processes (default: 1).")
    p.add_argument("--target", choices=("all", "registered", "filtered", "smplx", "mujoco"),
                   help="Default: all four products. A single target only saves that product.")
    p.add_argument("--trial", action="append", metavar="TRIAL",
                   help="Exact trial ID (repeatable). Default: build all available pairs or verify all 1,320.")
    p.add_argument("--model", type=Path, help="Neutral SMPL-X NPZ, required for smplx or all.")
    p.add_argument("--device", choices=("cuda", "cpu"), help="SMPL-X fitting device (default: cuda).")
    p.add_argument("--save-motion", action="store_true", help="Also save the native model motion beside each MP4.")
    args = p.parse_args()
    if args.verify_registered:
        if args.target or args.model or args.device or args.save_motion:
            p.error("--target, --model, --device and --save-motion apply only when building outputs.")
        if args.workers is not None and args.workers < 1:
            p.error("--workers must be positive.")
    elif args.workers is not None:
        p.error("--workers applies only to --verify-registered.")
    args.target = args.target or "all"
    args.device = args.device or "cuda"
    return args


def render(model, stage, trial, args):
    script = STAGES / f"filtered_to_{model}" / f"filtered_to_{model}.py"
    command = [sys.executable, "-B", str(script), "--input-dir", str(stage / "filtered"),
               "--trial", trial.name, "--output-dir", str(stage / model)]
    if model == "smplx":
        command.extend(("--model", str(args.model), "--device", args.device))
    if args.save_motion:
        option = "--save-parameters" if model == "smplx" else "--trajectory"
        command.extend((option, str(stage / model / (trial.name + ".npz"))))
    subprocess.run(command, check=True)


def register(trial, manus, motive):
    from registration import build_table

    source = raw_path(trial)
    table = build_table(motive / source, manus / source, trial.side)
    if len(table) != trial.rows:
        raise ValueError(f"{trial.name}: expected {trial.rows} registered frames, obtained {len(table)}.")
    return table


def compare_trial(trial, manus, motive, reference):
    from registration import compare_table

    try:
        table = register(trial, manus, motive)
        return trial.name, len(table), compare_table(table, reference / trial.relative), None
    except (OSError, ValueError) as exc:
        return trial.name, 0, None, str(exc)


def verification_summary(results):
    verified = failed = rows = 0
    position_max = rotation_max = 0.0
    for name, count, errors, failure in results:
        if failure is not None:
            failed += 1
            print(f"{name}: {failure}", file=sys.stderr)
            continue
        verified += 1
        rows += count
        position_max = max(position_max, errors["position_max_mm"])
        rotation_max = max(rotation_max, errors["quaternion_max_abs"])
    print(json.dumps({"verified": verified, "failed": failed, "verified_rows": rows,
                      "position_component_max_mm": position_max if verified else None,
                      "quaternion_component_max_abs": rotation_max if verified else None}))
    return int(failed != 0)


def verify(trials, manus, motive, reference, workers):
    for trial in trials:
        if not (reference / trial.relative).is_file():
            raise ValueError(f"Missing registered reference: {reference / trial.relative}")
    compare = partial(compare_trial, manus=manus, motive=motive, reference=reference)
    if workers == 1:
        return verification_summary(map(compare, trials))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return verification_summary(pool.map(compare, trials))


def process(trial, manus, motive, stage, args):
    from grasp_filter.trials import convert

    table = register(trial, manus, motive)
    registered = stage / "registered" / trial.relative
    registered.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(registered, index=False)
    if args.target == "registered":
        return
    # Read serialized registration with the same float parser as the standalone filter.
    frame, rowmap = convert(registered, trial)
    filtered = stage / "filtered" / trial.relative
    filtered.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(filtered, index=False, float_format="%.17g")
    rowmap.to_csv(filtered.with_suffix(".rowmap.csv"), index=False, float_format="%.17g")
    for model in ("smplx", "mujoco"):
        if args.target in (model, "all"):
            render(model, stage, trial, args)


def main():
    args = parse_args()
    manus, motive = raw_directories(args)
    sys.path.insert(0, str(STAGES / "raw_to_registered"))
    sys.path.insert(0, str(STAGES / "registered_to_filtered"))
    from grasp_filter.trials import catalog

    records = catalog()
    trials = select_trials(records, args.trial, manus, motive)
    if args.verify_registered:
        if not args.trial and len(trials) != len(records):
            raise ValueError(f"Found {len(trials)} of {len(records)} raw pairs. "
                             "Verify a subset by selecting its trial IDs with --trial.")
        return verify(trials, manus, motive, args.verify_registered, args.workers or 1)
    output = args.output_dir.resolve()
    protected = {manus, motive}
    for parent in {manus.parent, motive.parent}:
        protected.update(path.resolve() for path in parent.glob("Registration_data_GRASP*") if path.is_dir())
    if any(output.is_relative_to(tier) or tier.is_relative_to(output) for tier in protected):
        raise ValueError("Choose an output folder separate from the input and distributed data tiers.")
    if args.target in ("all", "smplx") and (not args.model or not args.model.is_file()):
        raise ValueError("For this target, supply --model with the path to your SMPLX_NEUTRAL.npz.")
    if args.save_motion and args.target in ("registered", "filtered"):
        raise ValueError("--save-motion applies to model videos.")
    for trial in trials:
        for _, relative in products(trial, args.target, args.save_motion):
            check_destination(output, relative)
    output.mkdir(parents=True, exist_ok=True)
    for index, trial in enumerate(trials, 1):
        print(f"[{index}/{len(trials)}] {trial.name}", flush=True)
        files = products(trial, args.target, args.save_motion)
        with TemporaryDirectory(dir=output, prefix=".grasp-") as temporary:
            stage = Path(temporary)
            process(trial, manus, motive, stage, args)
            publish(stage, output, files)
        for _, file in files:
            print(output / file, flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except (ImportError, OSError, ValueError) as exc:
        sys.exit(str(exc))
