#!/usr/bin/env python3
"""Add simulator sequences to a prepared real dataset's train split.

The matched-study pipeline uses CARLA ghosts only as a *pretraining* corpus.
This builds the alternative: the simulator data stays in the training mix
while the model fine-tunes on real data, so it acts as a regulariser against
scenario-specific cues rather than as an initialisation. Nothing is copied --
the output directory holds only a manifest with absolute sequence paths.

Validation and test splits are passed through from the real dataset
untouched. Simulator sequences are taken only from the synthetic dataset's
train split, so no synthetic validation or test sequence ever reaches the
training mix.

Example:
  python3 make_mixed_train_split.py \
    --real /storage/vaibhav/s2r_results/ghost_real_scenario_val \
    --synthetic /storage/vaibhav/s2r_results/ghost_carla_matched_v1_prepared \
    --synthetic-count 13 \
    --output /storage/vaibhav/s2r_results/f1_study/mixed_scenario_val
"""

import argparse
import hashlib
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True, help="prepared real dataset")
    parser.add_argument("--synthetic", required=True, help="prepared simulator dataset")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--synthetic-count",
        type=int,
        default=None,
        help="how many simulator train sequences to add (default: all)",
    )
    parser.add_argument(
        "--keep-synthetic-val",
        action="store_true",
        help="also keep the simulator val split as extra validation (off by "
        "default: validation must stay real to measure transfer)",
    )
    return parser.parse_args()


def load_manifest(directory):
    path = Path(directory) / "manifest.json"
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    return manifest


def absolute_records(manifest, directory):
    """Rewrite each sequence path to an absolute path and return copies."""

    root = Path(directory).resolve()
    records = []
    for record in manifest["sequences"]:
        copied = dict(record)
        path = Path(copied["path"])
        copied["path"] = str(path if path.is_absolute() else (root / path).resolve())
        records.append(copied)
    return records


def deterministic_order(records, salt):
    """Order simulator sequences by a stable hash of the name.

    A deterministic subset means the same experiment can be rebuilt byte for
    byte, and the choice cannot accidentally favour an easy sequence.
    """

    def key(record):
        digest = hashlib.sha1(f"{salt}:{record['name']}".encode("utf-8")).hexdigest()
        return digest

    return sorted(records, key=key)


def main():
    args = parse_args()
    real = load_manifest(args.real)
    synthetic = load_manifest(args.synthetic)
    if real.get("feature_schema") != synthetic.get("feature_schema"):
        raise SystemExit(
            "feature schema mismatch: "
            f"{real.get('feature_schema')} vs {synthetic.get('feature_schema')}"
        )
    if tuple(real.get("feature_names", ())) != tuple(synthetic.get("feature_names", ())):
        raise SystemExit("feature ordering mismatch between the two datasets")

    real_records = absolute_records(real, args.real)
    synthetic_records = [
        record
        for record in absolute_records(synthetic, args.synthetic)
        if record.get("split") == "train"
    ]
    selected = deterministic_order(synthetic_records, args.real)
    if args.synthetic_count is not None:
        selected = selected[: args.synthetic_count]

    merged = []
    for record in real_records:
        if record.get("split") == "train":
            merged.append(record)
    for record in selected:
        copied = dict(record)
        copied["split"] = "train"
        # Prefix so a simulator sequence can never collide with a real one.
        copied["name"] = f"sim_{copied['name']}"
        merged.append(copied)
    for record in real_records:
        if record.get("split") in ("val", "test"):
            merged.append(record)
    if args.keep_synthetic_val:
        for record in absolute_records(synthetic, args.synthetic):
            if record.get("split") == "val":
                copied = dict(record)
                copied["name"] = f"simval_{copied['name']}"
                merged.append(copied)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        key: value
        for key, value in real.items()
        if key not in ("sequences", "failures")
    }
    manifest["sequences"] = merged
    manifest["failures"] = []
    manifest["mixed_train"] = {
        "real_source": str(Path(args.real).resolve()),
        "synthetic_source": str(Path(args.synthetic).resolve()),
        "synthetic_sequences": [record["name"] for record in selected],
        "note": (
            "train split mixes real and simulator sequences; val and test are "
            "real only so every reported number still measures real transfer"
        ),
    }
    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    counts = {}
    for record in merged:
        counts.setdefault(record["split"], [0, 0, 0])
        counts[record["split"]][0] += 1
        counts[record["split"]][1] += int(record.get("real_points", 0))
        counts[record["split"]][2] += int(record.get("ghost_points", 0))
    for split, (sequences, real_points, ghost_points) in sorted(counts.items()):
        print(
            f"{split:5s} sequences={sequences:3d} real={real_points:8d} "
            f"ghost={ghost_points:7d}"
        )
    print(f"wrote {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
