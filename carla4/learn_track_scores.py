#!/usr/bin/env python3
"""Learn a per-track decision instead of averaging scores inside it.

The fixed rule averages the detector's score over a track and compares the
average to a threshold. That discards everything else the track knows: how
many scans it survived, how consistent its Doppler is, how spread out its
points are, whether its scores are uniformly high or one spike among noise.

This script fits a logistic model over those track descriptors on the
validation split and applies it to test once. Two honesty rules:

  * the model is fitted on validation only and never sees a test label;
  * the threshold is still chosen by leave-one-sequence-out validation F1, and
    because validation is used twice (fit + threshold) the validation number is
    optimistic by construction -- only the test column is a result.

Example:
  python3 learn_track_scores.py \
    --val fixed_val.npz --val matched10_val.npz \
    --test fixed_test.npz --test matched10_test.npz \
    --prepared /storage/vaibhav/s2r_results/ghost_real_official_v2 \
    --output /storage/vaibhav/s2r_results/f1_study/learned_tracks.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from evaluate_track_aggregation import (
    bootstrap_f1,
    build_tracks,
    gather_per_point,
    load_dump_with_geometry,
    load_positions,
    neighbourhood_scores,
)
from f1_protocol_study import (
    confusion,
    rank_normalise,
    threshold_plateau,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", action="append", required=True)
    parser.add_argument("--test", action="append", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--cluster-gate", type=float, default=0.6)
    parser.add_argument("--track-gate", type=float, default=1.2)
    parser.add_argument("--max-gap", type=int, default=5)
    parser.add_argument("--velocity-alpha", type=float, default=0.6)
    parser.add_argument("--plateau-slack", type=float, default=0.002)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def point_positions(sequence, indices, positions):
    output = np.empty((len(sequence), 2), dtype=np.float64)
    for name in sorted(set(sequence.tolist())):
        mask = sequence == name
        x, y = positions[name]
        output[mask, 0] = x[indices[mask]]
        output[mask, 1] = y[indices[mask]]
    return output


def cross_fitted_predictions(track_ids, ids, features, labels, sizes, sequence,
                            model_factory):
    """Score every validation track with a model that never saw its sequence.

    Comparing feature sets or model families on a fit-on-validation score is
    meaningless -- the model has memorised those tracks. This leaves each
    sequence out in turn so the comparison is honest.
    """

    predicted = np.full(len(features), np.nan)
    for name in sorted(set(sequence.tolist())):
        held_tracks = np.unique(track_ids[sequence == name])
        is_held = np.isin(ids, held_tracks)
        if is_held.all() or not is_held.any():
            continue
        model = model_factory()
        model.fit(
            features[~is_held], labels[~is_held], sample_weight=sizes[~is_held]
        )
        predicted[is_held] = model.predict_proba(features[is_held])[:, 1]
    return predicted


def track_descriptors(track_ids, scores, frame, xy, doppler,
                     relative_amplitude, pooled=None):
    """One row of descriptors per track.

    Deliberately made of scale-free or physically interpretable quantities so
    that a model fitted on validation has a chance of holding on test. Only
    quantities a vehicle can observe are used -- geometry, Doppler, amplitude,
    detector score and time. Annotation fields such as class_id, is_main and
    bounce_type are deliberately excluded because they are labels.
    """

    rows = []
    ids = []
    for track in np.unique(track_ids):
        selected = track_ids == track
        values = scores[selected]
        points = xy[selected]
        frames = frame[selected]
        ranges = np.hypot(points[:, 0], points[:, 1])
        span = int(frames.max() - frames.min()) + 1
        per_frame = [
            ranges[frames == value].mean() for value in np.unique(frames)
        ]
        frame_values = np.unique(frames).astype(np.float64)
        range_slope = (
            float(np.polyfit(frame_values, np.array(per_frame), 1)[0])
            if len(frame_values) > 1
            else 0.0
        )
        doppler_per_frame = [
            doppler[selected][frames == value].mean()
            for value in np.unique(frames)
        ]
        doppler_slope = (
            float(np.polyfit(frame_values, np.array(doppler_per_frame), 1)[0])
            if len(frame_values) > 1
            else 0.0
        )
        rows.append(
            [
                np.log1p(selected.sum()),
                len(np.unique(frame[selected])),
                values.mean(),
                np.median(values),
                values.std() if len(values) > 1 else 0.0,
                values.min(),
                values.max(),
                np.percentile(values, 90),
                np.percentile(values, 75) - np.percentile(values, 25),
                points[:, 0].std(),
                points[:, 1].std(),
                np.hypot(points[:, 0], points[:, 1]).mean(),
                np.abs(doppler[selected]).mean(),
                doppler[selected].std() if selected.sum() > 1 else 0.0,
                relative_amplitude[selected].mean(),
                relative_amplitude[selected].std()
                if selected.sum() > 1
                else 0.0,
                len(np.unique(frames)) / float(span),
                range_slope,
                doppler_slope,
                float(np.median(pooled[selected])) if pooled is not None else 0.0,
                float(pooled[selected].mean() - values.mean())
                if pooled is not None
                else 0.0,
            ]
        )
        ids.append(int(track))
    return np.array(rows, dtype=np.float64), np.array(ids)


def track_labels(track_ids, ids, target):
    """Majority label and size per track (tracks are nearly class-pure)."""

    labels = np.zeros(len(ids), dtype=np.int64)
    sizes = np.zeros(len(ids), dtype=np.int64)
    for position, track in enumerate(ids):
        selected = track_ids == track
        sizes[position] = int(selected.sum())
        labels[position] = int(round(target[selected].mean()))
    return labels, sizes


def main():
    args = parse_args()
    val = load_dump_with_geometry(args.val)
    test = load_dump_with_geometry(args.test)
    val_target, val_sequence, val_sensor, val_frame, val_indices, val_probs = val
    test_target, test_sequence, test_sensor, test_frame, test_indices, test_probs = test

    members = sorted(val_probs)
    if set(members) != set(test_probs):
        raise SystemExit("validation and test member sets differ")

    def fused(probabilities):
        return np.median(
            [rank_normalise(probabilities[name]) for name in members], axis=0
        )

    val_score = fused(val_probs)
    test_score = fused(test_probs)

    val_positions, _, val_doppler = load_positions(args.prepared, val_sequence)
    test_positions, _, test_doppler = load_positions(args.prepared, test_sequence)
    val_xy = point_positions(val_sequence, val_indices, val_positions)
    test_xy = point_positions(test_sequence, test_indices, test_positions)
    val_vr = gather_per_point(val_sequence, val_indices, val_doppler)
    test_vr = gather_per_point(test_sequence, test_indices, test_doppler)

    def relative_amplitude(sequence, indices):
        table = {}
        manifest = Path(args.prepared) / "manifest.json"
        with manifest.open("r", encoding="utf-8") as handle:
            records = {record["name"]: record for record in json.load(handle)["sequences"]}
        for name in sorted(set(sequence.tolist())):
            path = Path(records[name]["path"])
            if not path.is_absolute():
                path = Path(args.prepared) / path
            with np.load(path, allow_pickle=True) as archive:
                table[name] = archive["rel_log_amplitude"].astype(np.float64)
        return gather_per_point(sequence, indices, table)

    val_amp = relative_amplitude(val_sequence, val_indices)
    test_amp = relative_amplitude(test_sequence, test_indices)

    # Pool across both sensors: their observations of one object sit ~0.46 m
    # apart because the sensors are mounted at different points on the car, so
    # a single-sensor pool cannot see the other radar's evidence. The track
    # model is free to discount this feature if it is not informative.
    val_pooled = neighbourhood_scores(
        val_sequence, val_sensor, val_frame, val_xy, val_score, 1.2, 2,
        combine_sensors=True,
    )
    test_pooled = neighbourhood_scores(
        test_sequence, test_sensor, test_frame, test_xy, test_score, 1.2, 2,
        combine_sensors=True,
    )

    val_tracks = build_tracks(
        val_sequence, val_sensor, val_frame, val_xy,
        args.cluster_gate, args.track_gate, args.max_gap, args.velocity_alpha,
    )
    test_tracks = build_tracks(
        test_sequence, test_sensor, test_frame, test_xy,
        args.cluster_gate, args.track_gate, args.max_gap, args.velocity_alpha,
    )

    val_features, val_ids = track_descriptors(
        val_tracks, val_score, val_frame, val_xy, val_vr, val_amp, val_pooled
    )
    test_features, test_ids = track_descriptors(
        test_tracks, test_score, test_frame, test_xy, test_vr, test_amp,
        test_pooled,
    )
    val_labels, val_sizes = track_labels(val_tracks, val_ids, val_target)

    def expand(track_ids, ids, probabilities):
        lookup = dict(zip(ids.tolist(), probabilities.tolist()))
        return np.array([lookup[int(track)] for track in track_ids])

    families = {
        "logistic": lambda: LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced"
        ),
        "gradient_boosting": lambda: HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, learning_rate=0.05,
            class_weight="balanced",
        ),
    }
    validation_scores = {}
    for family, factory in families.items():
        validation_scores[family] = cross_fitted_predictions(
            val_tracks, val_ids, val_features, val_labels, val_sizes,
            val_sequence, factory,
        )
    # Pick the family by the cross-fitted validation score, before test is read.
    def validation_f1(values):
        expanded = rank_normalise(expand(val_tracks, val_ids, values))
        threshold = threshold_plateau(
            val_target, expanded, args.plateau_slack
        )
        return confusion(val_target, expanded, threshold)["f1"]

    ranking = sorted(
        families, key=lambda name: validation_f1(validation_scores[name]),
        reverse=True,
    )
    chosen = ranking[0]
    print(f"cross-fitted validation F1 by family: "
          + ", ".join(f"{name} {validation_f1(validation_scores[name]):.4f}"
                      for name in ranking))
    model = families[chosen]()
    model.fit(val_features, val_labels, sample_weight=val_sizes)

    def fixed_aggregate(track_ids, score):
        output = score.copy()
        for track in np.unique(track_ids):
            selected = track_ids == track
            output[selected] = score[selected].mean()
        return output

    results = {}
    configs = {
        "fixed_track_mean": (
            fixed_aggregate(val_tracks, val_score),
            fixed_aggregate(test_tracks, test_score),
        ),
        "learned_track_crossfit": (
            expand(val_tracks, val_ids, validation_scores[chosen]),
            None,
        ),
        "learned_track": (
            expand(val_tracks, val_ids, model.predict_proba(val_features)[:, 1]),
            expand(
                test_tracks, test_ids, model.predict_proba(test_features)[:, 1]
            ),
        ),
    }
    for name, (val_values, test_values) in configs.items():
        val_rank = rank_normalise(val_values)
        threshold = threshold_plateau(val_target, val_rank, args.plateau_slack)
        results[name] = {
            "val_threshold": threshold,
            "val": confusion(val_target, val_rank, threshold),
            "test": None
            if test_values is None
            else confusion(
                test_target, rank_normalise(test_values), threshold
            ),
        }

    coefficients = None
    if chosen == "logistic":
        coefficients = {
            name: float(value)
        for name, value in zip(
                [
                    "log_points", "frames", "mean", "median", "std", "min",
                    "max", "p90", "iqr", "x_std", "y_std", "mean_range",
                    "abs_doppler", "doppler_std", "mean_rel_amp",
                    "rel_amp_std", "coverage", "range_slope",
                    "doppler_slope", "pooled_median", "pooled_minus_track",
                ],
                model.coef_[0],
            )
        }
    rng = np.random.default_rng(args.seed)
    learned = results["learned_track"]
    test_rank = rank_normalise(
        expand(test_tracks, test_ids, model.predict_proba(test_features)[:, 1])
    )
    report = {
        "bootstrap": bootstrap_f1(
            test_target, test_sequence, test_rank >= learned["val_threshold"],
            args.bootstrap, rng,
        ),
        "protocol": {
            "note": (
                "classifier fitted on validation only; threshold by "
                "leave-one-sequence-out validation F1; validation is therefore "
                "optimistic, test is not"
            ),
            "members": members,
            "cluster_gate_m": args.cluster_gate,
            "track_gate_m": args.track_gate,
            "max_gap": args.max_gap,
            "val_tracks": int(len(val_ids)),
            "test_tracks": int(len(test_ids)),
        },
        "chosen_family": chosen,
        "coefficients": coefficients,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"{'rule':26s} {'valF1':>7s} {'testP':>7s} {'testR':>7s} {'testF1':>7s}")
    for name, block in results.items():
        if block["test"] is None:
            print(f"{name:26s} {block['val']['f1']:7.4f}   (validation only)")
            continue
        print(
            f"{name:26s} {block['val']['f1']:7.4f} "
            f"{block['test']['precision']:7.4f} {block['test']['recall']:7.4f} "
            f"{block['test']['f1']:7.4f}"
        )
    print()
    if coefficients is not None:
        print("largest coefficients:")
        for name, value in sorted(
            coefficients.items(), key=lambda item: abs(item[1]), reverse=True
        )[:6]:
            print(f"  {name:18s} {value:+.3f}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
