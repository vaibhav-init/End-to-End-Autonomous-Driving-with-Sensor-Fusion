#!/usr/bin/env python3
"""Honest F1 protocol for the radar ghost detector.

The whole point of this script is that *nothing* is chosen on the test split.
Every decision -- which members to fuse, which fusion rule, which score
normalisation, which decision threshold -- is taken on validation scores and
then frozen before the test split is scored once.

Why a separate script instead of extending evaluate_ghost_transfer.py analyze:
that tool hard-codes the <=1% real-FPR threshold rule, which is the old
objective. Here the objective is F1, so the threshold is the one that
maximises validation F1, and the fusion rule / member set are also selected
by validation F1. The test-split "oracle" F1 (the best possible threshold on
test itself) is reported too, but explicitly flagged as test-fitted: it is a
diagnostic of how much of the loss is threshold transfer versus ranking
quality, never a headline.

Inputs are the per-point score dumps written by
``evaluate_ghost_transfer.py dump`` (arrays ``target``, ``sequence``,
``sensor``, ``frame`` and one ``prob__<name>`` per checkpoint).

Threshold rules compared here:

  argmax    the single threshold that maximises validation F1
  plateau   the median of every threshold within ``--plateau-slack`` of the
            validation maximum, which is less sensitive to the sampling noise
            in the validation F1 curve

The rule is chosen by leave-one-sequence-out (LOSSOO) validation F1, which is
the only label-side estimate of *transfer* available without touching test.
Validation sequences come from distinct scenarios in the official RGD split,
so LOSSOO is effectively leave-one-scenario-out.

Example:
  python3 f1_protocol_study.py \
    --val /storage/vaibhav/s2r_results/combined10_val_scores.npz \
    --val /storage/vaibhav/s2r_results/f1_study/soups_val.npz \
    --test /storage/vaibhav/s2r_results/combined10_test_scores.npz \
    --test /storage/vaibhav/s2r_results/f1_study/soups_test.npz \
    --family matched \
    --output /storage/vaibhav/s2r_results/f1_study/leaderboard.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

PROB_PREFIX = "prob__"
IDENTITY_FIELDS = ("target", "sequence", "sensor", "frame", "indices")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val",
        action="append",
        required=True,
        help="validation score .npz; repeat to merge several dumps",
    )
    parser.add_argument(
        "--test",
        action="append",
        required=True,
        help="test score .npz; repeat to merge several dumps",
    )
    parser.add_argument("--output", required=True, help="report .json path")
    parser.add_argument(
        "--family",
        default="all",
        help=(
            "comma-separated member names or a prefix group "
            "('matched', 'ro', 'soup'); 'all' keeps every checkpoint"
        ),
    )
    parser.add_argument(
        "--fusion",
        action="append",
        choices=("mean", "logit", "rank"),
        help="repeat to compare fusion rules; default mean+logit+rank",
    )
    parser.add_argument(
        "--plateau-slack",
        type=float,
        default=0.002,
        help="absolute validation-F1 slack that defines the plateau",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="cluster-bootstrap resamples over test sequences (0 disables)",
    )
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument(
        "--max-greedy-size",
        type=int,
        default=6,
        help="largest forward-selected fusion considered on validation",
    )
    return parser.parse_args()


# ---------------------------------------------------------------- loading


def load_dump(paths):
    """Load one or more dumps into aligned per-point arrays.

    Every dump must cover the same point set in the same order, because the
    whole analysis relies on column-wise fusion of per-point scores. The
    identity fields are compared explicitly rather than trusted.
    """

    target = None
    sequence = None
    probabilities = {}
    for path in paths:
        with np.load(path, allow_pickle=True) as archive:
            names = sorted(
                key[len(PROB_PREFIX) :]
                for key in archive.files
                if key.startswith(PROB_PREFIX)
            )
            if not names:
                raise SystemExit(f"{path}: no {PROB_PREFIX}<name> arrays")
            if target is None:
                target = archive["target"].astype(np.int64)
                sequence = archive["sequence"]
                identity = {
                    field: archive[field] for field in IDENTITY_FIELDS[2:]
                }
            else:
                if not np.array_equal(target, archive["target"].astype(np.int64)):
                    raise SystemExit(f"{path}: target array does not align")
                if not np.array_equal(sequence, archive["sequence"]):
                    raise SystemExit(f"{path}: sequence array does not align")
                for field, reference in identity.items():
                    if not np.array_equal(reference, archive[field]):
                        raise SystemExit(f"{path}: {field} array does not align")
            for name in names:
                if name in probabilities:
                    raise SystemExit(f"{path}: duplicate checkpoint {name!r}")
                probabilities[name] = archive[PROB_PREFIX + name].astype(
                    np.float64
                )
    return target, sequence, probabilities


def select_members(probabilities, family):
    """Resolve --family into an ordered member list."""

    names = sorted(probabilities)
    if family == "all":
        return names
    requested = [part.strip() for part in family.split(",") if part.strip()]
    members = []
    for part in requested:
        matched = [name for name in names if name.startswith(part)]
        if not matched:
            raise SystemExit(f"family member {part!r} matched no checkpoint")
        members.extend(matched)
    # Preserve dump order but drop duplicates introduced by overlapping
    # prefixes such as "matched" and "matched42".
    seen = set()
    ordered = []
    for name in names:
        if name in members and name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered


# ------------------------------------------------------------ transforms


def to_logit(values):
    clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
    return np.log(clipped) - np.log1p(-clipped)


def rank_normalise(values):
    """Map scores to their mid-rank in (0, 1], ties shared.

    Rank normalisation is what makes a *quantile* threshold portable across
    domains: the detector's probability scale drifts when the input
    distribution shifts, but the ordering of detections inside a split is
    comparable, so "keep the top q% of points" transfers where "keep
    probability >= 0.5" does not.
    """

    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    # Boundaries of runs of tied values.
    starts = np.flatnonzero(
        np.r_[True, sorted_values[1:] != sorted_values[:-1]]
    )
    ends = np.r_[starts[1:], len(values)]
    for start, end in zip(starts, ends):
        # Mid-rank of the tie group, scaled to a probability-like range.
        ranks[order[start:end]] = 0.5 * (start + end - 1) / max(len(values) - 1, 1)
    return ranks


def fuse(matrix, mode):
    """Fuse a (members, points) score matrix into one score vector."""

    if mode == "mean":
        return matrix.mean(axis=0)
    if mode == "logit":
        return to_logit(matrix).mean(axis=0)
    if mode == "rank":
        return np.mean([rank_normalise(row) for row in matrix], axis=0)
    raise ValueError(f"unknown fusion rule {mode!r}")


def normalise(values, mode):
    if mode == "rank":
        return rank_normalise(values)
    if mode == "logit":
        return to_logit(values)
    return values


# ------------------------------------------------------------- metrics


def f1_curve(target, scores):
    """Return thresholds, F1 and the confusion counts along a descending sweep.

    One entry per distinct score value, which is the complete set of decision
    boundaries. Exact, not histogram-binned: the official metrics module uses
    2000 bins, which is fine for reporting but blurs the threshold search.
    """

    order = np.argsort(-scores, kind="stable")
    ordered_target = target[order]
    ordered_scores = scores[order]
    true_positive = np.cumsum(ordered_target)
    false_positive = np.cumsum(1 - ordered_target)
    positives = int(ordered_target.sum())
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    recall = true_positive / max(positives, 1)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
    # Keep only the last index of each tie group: the boundary where the
    # score actually drops, so the threshold is a real score value.
    last_of_run = np.r_[ordered_scores[1:] != ordered_scores[:-1], True]
    keep = np.flatnonzero(last_of_run)
    return ordered_scores[keep], f1[keep], precision[keep], recall[keep]


def threshold_argmax(target, scores):
    thresholds, f1, _, _ = f1_curve(target, scores)
    best = float(f1.max())
    tied = np.flatnonzero(f1 >= best - 1e-12)
    # Several thresholds can reach the same F1; the middle of that tie block
    # is the least arbitrary pick.
    return float(thresholds[int(round(tied.mean()))])


def threshold_plateau(target, scores, slack):
    thresholds, f1, _, _ = f1_curve(target, scores)
    best = float(f1.max())
    eligible = np.flatnonzero(f1 >= best - abs(slack))
    return float(np.median(thresholds[eligible]))


def confusion(target, scores, threshold):
    predicted = scores >= threshold
    positive = target == 1
    true_positive = int(np.sum(predicted & positive))
    false_positive = int(np.sum(predicted & ~positive))
    false_negative = int(np.sum(~predicted & positive))
    true_negative = int(np.sum(~predicted & ~positive))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "threshold": float(threshold),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(precision + recall, 1e-12),
        "false_positive_rate": false_positive
        / max(false_positive + true_negative, 1),
    }


# ------------------------------------------------------- selection logic


def leave_one_sequence_out(target, sequence, scores, rule, slack):
    """Validation F1 with the threshold selected on the other sequences.

    This is the honest proxy for cross-domain threshold transfer, and the only
    criterion used to choose between the argmax and plateau rules. Official
    RGD validation sequences each come from a different scenario, so this is a
    leave-one-scenario-out estimate in practice.
    """

    predicted = np.zeros(len(target), dtype=bool)
    names = sorted(set(sequence.tolist()))
    for name in names:
        held_out = sequence == name
        train_mask = ~held_out
        if rule == "argmax":
            threshold = threshold_argmax(
                target[train_mask], scores[train_mask]
            )
        else:
            threshold = threshold_plateau(
                target[train_mask], scores[train_mask], slack
            )
        predicted[held_out] = scores[held_out] >= threshold
    positive = target == 1
    true_positive = int(np.sum(predicted & positive))
    false_positive = int(np.sum(predicted & ~positive))
    false_negative = int(np.sum(~predicted & positive))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "f1": 2.0 * precision * recall / max(precision + recall, 1e-12),
        "precision": precision,
        "recall": recall,
    }


def cluster_bootstrap(target, sequence, predictions, draws, rng):
    """Bootstrap F1 over sequences for one or more frozen decision vectors.

    Sequences are the independent unit here (frames inside a sequence share a
    scene), so resampling sequences is the conservative choice. Thresholds are
    already frozen in ``predictions``: this measures test-split uncertainty
    only, it does not re-select anything.
    """

    names = sorted(set(sequence.tolist()))
    per_sequence = []
    for name in names:
        mask = sequence == name
        per_sequence.append(
            (target[mask], {key: value[mask] for key, value in predictions.items()})
        )
    keys = list(predictions)
    values = {key: np.empty(draws, dtype=np.float64) for key in keys}
    for draw in range(draws):
        picks = rng.integers(0, len(names), size=len(names))
        counts = {key: [0, 0, 0] for key in keys}
        for index in picks:
            draw_target, draw_predicted = per_sequence[int(index)]
            positive = draw_target == 1
            for key in keys:
                predicted = draw_predicted[key]
                counts[key][0] += int(np.sum(predicted & positive))
                counts[key][1] += int(np.sum(predicted & ~positive))
                counts[key][2] += int(np.sum(~predicted & positive))
        for key in keys:
            tp, fp, fn = counts[key]
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            values[key][draw] = (
                2.0 * precision * recall / max(precision + recall, 1e-12)
            )
    report = {}
    for key in keys:
        report[key] = {
            "mean": float(values[key].mean()),
            "low_95": float(np.percentile(values[key], 2.5)),
            "high_95": float(np.percentile(values[key], 97.5)),
            "std": float(values[key].std(ddof=1)),
        }
    first = keys[0]
    report["deltas"] = {}
    for key in keys[1:]:
        delta = values[key] - values[first]
        report["deltas"][f"{key}-{first}"] = {
            "mean": float(delta.mean()),
            "low_95": float(np.percentile(delta, 2.5)),
            "high_95": float(np.percentile(delta, 97.5)),
            "fraction_negative": float(np.mean(delta < 0)),
        }
    report["draws"] = int(draws)
    return report


def greedy_forward(val_target, val_matrix, names, mode, max_size):
    """Forward-select fusion members by validation F1.

    Deliberately greedy rather than exhaustive: with 20 members the subset
    space is a million combinations and validation F1 differences at that
    granularity are sampling noise.
    """

    order = sorted(
        range(len(names)),
        key=lambda index: threshold_argmax(val_target, val_matrix[index]),
    )
    chosen = []
    best = -1.0
    for _ in range(min(max_size, len(names))):
        candidate_best = None
        for index in range(len(names)):
            if index in chosen:
                continue
            trial = chosen + [index]
            score = float(f1_curve(val_target, fuse(val_matrix[trial], mode))[1].max())
            if candidate_best is None or score > candidate_best[0]:
                candidate_best = (score, index)
        if candidate_best is None or candidate_best[0] <= best:
            break
        best, index = candidate_best
        chosen.append(index)
    return [names[index] for index in chosen], best


# ------------------------------------------------------------------ main


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    val_target, val_sequence, val_probabilities = load_dump(args.val)
    test_target, test_sequence, test_probabilities = load_dump(args.test)
    members = select_members(val_probabilities, args.family)
    if set(members) - set(test_probabilities):
        raise SystemExit("validation members missing from the test dumps")
    if len(val_target) != len(test_target):
        print(
            f"[note] validation ({len(val_target)} points) and test "
            f"({len(test_target)} points) differ in size; per-split metrics "
            "still apply, paired bootstrap needs equal lengths"
        )

    fusions = args.fusion or ["mean", "logit", "rank"]
    report = {
        "protocol": {
            "objective": "F1 on test, everything selected on validation",
            "threshold_rules": ["argmax", "plateau"],
            "plateau_slack": args.plateau_slack,
            "fusion_rules": fusions,
            "family": args.family,
            "bootstrap_draws": args.bootstrap,
            "seed": args.seed,
            "val_sources": [str(Path(path).resolve()) for path in args.val],
            "test_sources": [str(Path(path).resolve()) for path in args.test],
        },
        "counts": {
            "val_points": int(len(val_target)),
            "val_ghosts": int(val_target.sum()),
            "val_prior": float(val_target.mean()),
            "test_points": int(len(test_target)),
            "test_ghosts": int(test_target.sum()),
            "test_prior": float(test_target.mean()),
            "val_sequences": int(len(set(val_sequence.tolist()))),
            "test_sequences": int(len(set(test_sequence.tolist()))),
        },
        "members": members,
        "singles": {},
        "fusions": {},
        "rule_selection": {},
        "best_by_validation": {},
    }

    val_matrix = np.stack([val_probabilities[name] for name in members])
    test_matrix = np.stack([test_probabilities[name] for name in members])

    # Per-member results: normalisation is applied per model, threshold and
    # decision come from validation only.
    for index, name in enumerate(members):
        entry = {}
        for mode in ("raw", "rank"):
            val_scores = normalise(val_matrix[index], mode)
            test_scores = normalise(test_matrix[index], mode)
            lossoo_plateau = leave_one_sequence_out(
                val_target, val_sequence, val_scores, "plateau",
                args.plateau_slack,
            )
            threshold = threshold_plateau(
                val_target, val_scores, args.plateau_slack
            )
            entry[mode] = {
                "val_f1": float(
                    confusion(val_target, val_scores, threshold)["f1"]
                ),
                "val_threshold": threshold,
                "val_lossoo_f1": lossoo_plateau["f1"],
                "test": confusion(test_target, test_scores, threshold),
                "test_oracle_f1": float(
                    f1_curve(test_target, test_scores)[1].max()
                ),
            }
        report["singles"][name] = entry

    # Fusion results for the full member set, plus the greedy subset.
    for mode in fusions:
        val_scores = fuse(val_matrix, mode)
        test_scores = fuse(test_matrix, mode)
        entry = {"members": members}
        for rule in ("argmax", "plateau"):
            threshold = (
                threshold_argmax(val_target, val_scores)
                if rule == "argmax"
                else threshold_plateau(
                    val_target, val_scores, args.plateau_slack
                )
            )
            entry[rule] = {
                "val_threshold": threshold,
                "val": confusion(val_target, val_scores, threshold),
                "test": confusion(test_target, test_scores, threshold),
            }
        entry["val_lossoo"] = {
            rule: leave_one_sequence_out(
                val_target, val_sequence, val_scores, rule,
                args.plateau_slack,
            )
            for rule in ("argmax", "plateau")
        }
        entry["test_oracle_f1"] = float(f1_curve(test_target, test_scores)[1].max())
        greedy_members, greedy_val_f1 = greedy_forward(
            val_target, val_matrix, members, mode, args.max_greedy_size
        )
        greedy_indices = [members.index(name) for name in greedy_members]
        if len(greedy_indices) < len(members):
            greedy_val = fuse(val_matrix[greedy_indices], mode)
            greedy_test = fuse(test_matrix[greedy_indices], mode)
            greedy_threshold = threshold_plateau(
                val_target, greedy_val, args.plateau_slack
            )
            entry["greedy_subset"] = {
                "members": greedy_members,
                "val_f1": greedy_val_f1,
                "val_threshold": greedy_threshold,
                "test": confusion(test_target, greedy_test, greedy_threshold),
            }
        report["fusions"][mode] = entry

    # Choose the rule by leave-one-sequence-out validation F1: the only
    # transfer estimate available without touching test labels.
    rule_scores = {}
    for mode in fusions:
        for rule in ("argmax", "plateau"):
            rule_scores[f"{mode}:{rule}"] = report["fusions"][mode][
                "val_lossoo"
            ][rule]["f1"]
    best_label = max(rule_scores, key=rule_scores.get)
    report["rule_selection"] = {
        "criterion": "leave-one-sequence-out validation F1",
        "scores": rule_scores,
        "selected": best_label,
    }
    best_mode, best_rule = best_label.split(":")
    report["best_by_validation"] = {
        "label": best_label,
        "val_lossoo_f1": rule_scores[best_label],
        "test": report["fusions"][best_mode][best_rule]["test"],
        "val_threshold": report["fusions"][best_mode][best_rule][
            "val_threshold"
        ],
    }

    # Bootstrap uncertainty for the headline configuration, paired against the
    # median single member of the same family. The reference is chosen on
    # validation F1, never on test, so the comparison stays honest.
    if args.bootstrap > 0:
        mode, rule = best_mode, best_rule
        test_scores = fuse(test_matrix, mode)
        threshold = report["fusions"][mode][rule]["val_threshold"]
        predictions = {"fusion": test_scores >= threshold}
        median_member = sorted(
            members,
            key=lambda name: report["singles"][name]["rank"]["val_f1"],
        )[len(members) // 2]
        member_scores = normalise(
            test_probabilities[median_member], "rank"
        )
        member_threshold = report["singles"][median_member]["rank"][
            "val_threshold"
        ]
        predictions[f"single_{median_member}"] = member_scores >= member_threshold
        report["headline_bootstrap"] = cluster_bootstrap(
            test_target, test_sequence, predictions, args.bootstrap, rng
        )
        report["headline_bootstrap"]["reference_member"] = median_member

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"{'configuration':34s} {'valF1':>6s} {'valLOO':>7s} "
          f"{'testP':>6s} {'testR':>6s} {'testF1':>6s} {'oracle':>7s}")
    for name, entry in report["singles"].items():
        block = entry["rank"]
        print(
            f"{name + ' [rank]':34s} {block['val_f1']:6.4f} "
            f"{block['val_lossoo_f1']:7.4f} "
            f"{block['test']['precision']:6.4f} "
            f"{block['test']['recall']:6.4f} "
            f"{block['test']['f1']:6.4f} {block['test_oracle_f1']:7.4f}"
        )
    for mode, entry in report["fusions"].items():
        for rule in ("argmax", "plateau"):
            block = entry[rule]
            print(
                f"{mode + ':' + rule:34s} "
                f"{block['val']['f1']:6.4f} "
                f"{entry['val_lossoo'][rule]['f1']:7.4f} "
                f"{block['test']['precision']:6.4f} "
                f"{block['test']['recall']:6.4f} "
                f"{block['test']['f1']:6.4f} "
                f"{entry['test_oracle_f1']:7.4f}"
            )
    print()
    print(f"selected by {report['rule_selection']['criterion']}: {best_label}")
    if "headline_bootstrap" in report:
        boot = report["headline_bootstrap"]
        print(
            f"test F1 {report['best_by_validation']['test']['f1']:.4f} "
            f"(95% CI {boot['fusion']['low_95']:.4f}-"
            f"{boot['fusion']['high_95']:.4f}, {boot['draws']} cluster draws)"
        )
        reference = f"single_{boot['reference_member']}"
        delta = boot["deltas"][f"{reference}-fusion"]
        print(
            f"vs single {boot['reference_member']}: "
            f"F1 {boot[reference]['mean']:.4f}, "
            f"delta (single - fusion) {delta['mean']:+.4f} "
            f"[{delta['low_95']:+.4f}, {delta['high_95']:+.4f}]"
        )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
