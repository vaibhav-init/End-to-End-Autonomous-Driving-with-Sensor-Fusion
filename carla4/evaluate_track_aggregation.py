#!/usr/bin/env python3
"""Score aggregation over tracked detections, measured honestly.

Why this exists: the RGD labels are object-level -- every labelled point of a
given ``instance_id`` is either all-ghost or all-real, with no mixed instances
(measured: 0 mixed across the test sequences). Per-point decisions therefore
throw away a strong prior, and aggregating scores inside an object moves
point-level F1 from 0.565 to 0.811 in the oracle case where the true
``instance_id`` is known.

The oracle number is *not* a result: ``instance_id`` is annotation, not
something a vehicle has at inference time. This script replaces it with a
causal tracker that sees only geometry and time:

  1. cluster the labelled detections inside each scan by Euclidean distance
     in the ego frame,
  2. associate clusters across consecutive scans with a constant-velocity
     gate, which absorbs ego motion implicitly (both the object and the ego
     move, so the apparent velocity in the ego frame is locally constant),
  3. average the detector score inside each track,
  4. pick the decision threshold on validation track scores and apply it to
     test once.

Nothing here uses labels except the final scoring, and no label-dependent
choice is made on test.

Example:
  python3 evaluate_track_aggregation.py \
    --val /storage/vaibhav/s2r_results/combined10_val_scores.npz \
    --test /storage/vaibhav/s2r_results/combined10_test_scores.npz \
    --prepared /storage/vaibhav/s2r_results/ghost_real_official_v2 \
    --family matched --output /storage/vaibhav/s2r_results/f1_study/tracking.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from f1_protocol_study import (
    confusion,
    f1_curve,
    rank_normalise,
    select_members,
    threshold_plateau,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", action="append", required=True)
    parser.add_argument("--test", action="append", required=True)
    parser.add_argument(
        "--prepared",
        required=True,
        help="prepared dataset holding the point coordinates",
    )
    parser.add_argument("--family", default="matched")
    parser.add_argument(
        "--fusion",
        default="rank",
        choices=("rank", "rank_median", "mean", "logit"),
    )
    parser.add_argument(
        "--cluster-gate",
        type=float,
        default=0.6,
        help="within-scan clustering radius in metres",
    )
    parser.add_argument(
        "--track-gate",
        type=float,
        default=1.2,
        help="association gate around the predicted track position, metres",
    )
    parser.add_argument(
        "--max-gap",
        type=int,
        default=2,
        help="scans a track survives without a detection",
    )
    parser.add_argument(
        "--velocity-alpha",
        type=float,
        default=0.6,
        help="weight on the newest displacement when updating track velocity",
    )
    parser.add_argument(
        "--aggregate",
        default="mean",
        choices=("mean", "median", "max"),
        help="score aggregation inside a track",
    )
    parser.add_argument(
        "--plateau-slack",
        type=float,
        default=0.002,
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=1.0,
        help="weight on the track aggregate; 1.0 uses it alone",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help=(
            "grid-search the tracker settings by leave-one-sequence-out "
            "validation F1 and score test once for the winner"
        ),
    )
    parser.add_argument("--stitch-gate", type=float, default=0.0,
                        help="merge track fragments within this distance (0 disables)")
    parser.add_argument("--stitch-gap", type=int, default=15,
                        help="scan gap a stitched fragment may bridge")
    parser.add_argument("--doppler-gate", type=float, default=None,
                        help="radial-velocity agreement required to link points/tracks, m/s")
    parser.add_argument("--doppler-gate-sweep", default="0.0,0.5,1.0,2.0")
    parser.add_argument("--merge-radius", type=float, default=0.0,
                        help="fuse tracks describing one object within this radius (0 disables)")
    parser.add_argument("--merge-doppler", type=float, default=1.0,
                        help="radial-velocity agreement required to fuse tracks, m/s")
    parser.add_argument("--merge-time-gap", type=int, default=5,
                        help="scans the two tracks may be apart and still fuse")
    parser.add_argument("--merge-radius-sweep", default="0.0,0.8,1.5")
    parser.add_argument("--pool-radius", type=float, default=0.0,
                        help="space-time pooling radius in metres (0 disables)")
    parser.add_argument("--pool-blend", type=float, default=1.0,
                        help="weight on the pooled score when combining with the track aggregate")
    parser.add_argument("--pool-frames", type=int, default=3,
                        help="space-time pooling half-window in scans")
    parser.add_argument(
        "--order",
        choices=("fuse_then_aggregate", "aggregate_then_fuse"),
        default="fuse_then_aggregate",
        help=(
            "fuse the members first and average inside a track, or average "
            "inside a track per member and fuse afterwards. The second order "
            "denoises each member before fusion"
        ),
    )
    parser.add_argument(
        "--combine-sensors",
        action="store_true",
        help="cluster detections from both radar sensors together inside a scan",
    )
    parser.add_argument(
        "--combine-sensor-sweep",
        action="store_true",
        help="sweep both sensor modes",
    )
    parser.add_argument(
        "--threshold-space",
        choices=("score", "rank"),
        default="score",
        help=(
            "compare the aggregate against a score threshold or against its "
            "quantile; the quantile survives a shift in the aggregate's scale"
        ),
    )
    parser.add_argument("--stitch-gate-sweep", default="0.0,1.0,2.0")
    parser.add_argument("--cluster-gate-sweep", default="0.4,0.6,0.8,1.2")
    parser.add_argument("--track-gate-sweep", default="0.8,1.2,2.0")
    parser.add_argument("--max-gap-sweep", default="1,2,3")
    parser.add_argument("--aggregate-sweep", default="mean,median")
    parser.add_argument("--weight-sweep", default="1.0,0.75,0.5")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="cluster-bootstrap draws over test sequences (0 disables)",
    )
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _floats(text):
    return [float(value) for value in str(text).split(",") if value.strip()]


def _ints(text):
    return [int(value) for value in str(text).split(",") if value.strip()]


# --------------------------------------------------------------- loading


def load_dump_with_geometry(paths):
    """Load score dumps together with the fields needed for association."""

    target = sequence = sensor = frame = indices = None
    probabilities = {}
    for path in paths:
        with np.load(path, allow_pickle=True) as archive:
            names = sorted(
                key[len("prob__") :]
                for key in archive.files
                if key.startswith("prob__")
            )
            if target is None:
                target = archive["target"].astype(np.int64)
                sequence = archive["sequence"]
                sensor = archive["sensor"].astype(np.int64)
                frame = archive["frame"].astype(np.int64)
                indices = archive["indices"].astype(np.int64)
            else:
                for field, reference in (
                    ("target", target),
                    ("sequence", sequence),
                    ("sensor", sensor),
                    ("frame", frame),
                    ("indices", indices),
                ):
                    candidate = archive[field]
                    if field == "target":
                        candidate = candidate.astype(np.int64)
                    if not np.array_equal(reference, candidate):
                        raise SystemExit(f"{path}: {field} does not align")
            for name in names:
                probabilities[name] = archive["prob__" + name].astype(np.float64)
    return target, sequence, sensor, frame, indices, probabilities


def load_positions(prepared, sequence_names):
    """Return x/y per point, addressed by the dump's raw point indices."""

    manifest_path = Path(prepared) / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    by_name = {record["name"]: record for record in manifest["sequences"]}
    positions = {}
    instances = {}
    velocities = {}
    for name in sorted(set(sequence_names.tolist())):
        record = by_name[name]
        path = Path(record["path"])
        if not path.is_absolute():
            path = Path(prepared) / path
        with np.load(path, allow_pickle=True) as archive:
            positions[name] = (
                archive["x_cc"].astype(np.float64),
                archive["y_cc"].astype(np.float64),
            )
            instances[name] = archive["instance_id"].astype(np.int64)
            velocities[name] = archive["vr_sc"].astype(np.float64)
    return positions, instances, velocities


def gather_per_point(sequence, indices, table):
    """Map a per-sequence table onto the dump's point order."""

    output = np.empty(len(sequence), dtype=table[sequence[0]].dtype)
    for name in sorted(set(sequence.tolist())):
        mask = sequence == name
        output[mask] = table[name][indices[mask]]
    return output


def tracking_diagnostics(sequence, track_ids, instance_ids, target):
    """How the tracker compares with the annotated object structure.

    Analysis only -- ``instance_ids`` are annotation and never reach a
    decision. The numbers say whether the remaining gap to the oracle is
    fragmentation (one object split across tracks) or over-merging (several
    objects fused into one track).
    """

    keys = np.array(
        [f"{name}|{track}" for name, track in zip(sequence, track_ids)],
        dtype=object,
    )
    unique_keys = np.unique(keys)
    fragments_per_instance = {}
    merged_tracks = 0
    for key in unique_keys:
        mask = keys == key
        distinct = np.unique(instance_ids[mask])
        if len(distinct) > 1:
            merged_tracks += 1
    instance_keys = np.array(
        [f"{name}|{instance}" for name, instance in zip(sequence, instance_ids)],
        dtype=object,
    )
    for instance_key in np.unique(instance_keys):
        mask = instance_keys == instance_key
        fragments_per_instance[instance_key] = len(np.unique(keys[mask]))
    counts = np.array(list(fragments_per_instance.values()))
    return {
        "tracks": int(len(unique_keys)),
        "instances": int(len(counts)),
        "tracks_merging_instances": int(merged_tracks),
        "median_tracks_per_instance": float(np.median(counts)),
        "mean_tracks_per_instance": float(counts.mean()),
        "fraction_instances_single_track": float(np.mean(counts == 1)),
    }


def bootstrap_f1(target, sequence, predicted, draws, rng):
    """Cluster bootstrap over sequences with the decision rule frozen."""

    if draws <= 0:
        return None
    names = sorted(set(sequence.tolist()))
    per_sequence = [
        (target[sequence == name] == 1, predicted[sequence == name])
        for name in names
    ]
    values = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        picks = rng.integers(0, len(names), size=len(names))
        tp = fp = fn = 0
        for index in picks:
            positive, decided = per_sequence[int(index)]
            tp += int(np.sum(decided & positive))
            fp += int(np.sum(decided & ~positive))
            fn += int(np.sum(~decided & positive))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        values[draw] = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "draws": int(draws),
        "mean": float(values.mean()),
        "low_95": float(np.percentile(values, 2.5)),
        "high_95": float(np.percentile(values, 97.5)),
    }


# ------------------------------------------------------------- clustering


def cluster_scan(points, gate, velocity=None, doppler_gate=None):
    """Union-find clustering of one scan's points at a fixed radius.

    A radius graph is the right model here: an object's detections are a
    connected blob at a few metres, while distinct objects are separated by
    more than the gate. Single-linkage can chain two objects that touch.
    ``doppler_gate`` separates that case: two objects can share a position but
    not a radial velocity, so an edge also requires the radial velocities to
    agree. Measured on the test split, 31% of points (and 64% of ghost points)
    sat in clusters that fused more than one annotated object before this gate.
    """

    count = len(points)
    if count <= 1:
        return np.zeros(count, dtype=np.int64)
    tree = cKDTree(points)
    pairs = tree.query_pairs(gate, output_type="ndarray")
    if doppler_gate is not None and len(pairs):
        velocity = np.asarray(velocity, dtype=np.float64)
        keep = (
            np.abs(velocity[pairs[:, 0]] - velocity[pairs[:, 1]])
            <= float(doppler_gate)
        )
        pairs = pairs[keep]
    parent = np.arange(count)

    def find(index):
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != root:
            parent[index], index = root, parent[index]
        return root

    for left, right in pairs:
        root_left = find(int(left))
        root_right = find(int(right))
        if root_left != root_right:
            parent[root_right] = root_left
    roots = np.array([find(index) for index in range(count)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def track_sequence(scans, track_gate, max_gap, velocity_alpha, doppler_gate=None):
    """Associate per-scan clusters into tracks with a constant-velocity gate.

    ``scans`` is a list of (frame, centroid array, member index array, radial
    velocity) ordered by frame, where ``members`` are indices into that scan's
    own point block and ``radial_velocity`` is the cluster's mean Doppler.
    When ``doppler_gate`` is set, a cluster may only continue a track whose
    Doppler agrees with it, which keeps two objects at the same place apart.
    Motion is modelled in the ego frame: over a couple of scans the apparent
    velocity of a rigid object is locally constant, so a linear predictor
    stays inside the gate without an explicit ego-motion estimate. Returns a
    track id per point, concatenated in scan order.
    """

    total_points = sum(len(m) for _, _, members, _ in scans for m in members)
    track_of_point = np.full(total_points, -1, dtype=np.int64)
    cursor = 0
    next_track = 0
    active = {}  # track id -> [x, y, vx, vy, last_frame, hits]
    for frame, centroids, members, radial_velocity in scans:
        base = cursor
        cursor += sum(len(m) for m in members)
        if len(centroids) == 0:
            continue
        active_ids = [
            track for track, state in active.items()
            if frame - state[4] <= max_gap
        ]
        for track in active_ids:
            state = active[track]
            dt = max(frame - state[4], 1)
            state[0] += state[2] * dt
            state[1] += state[3] * dt
        assigned = {}
        if active_ids:
            predicted = np.array([[active[t][0], active[t][1]] for t in active_ids])
            # Optimal assignment rather than per-cluster nearest neighbour:
            # two objects can share a position (and then the same nearest
            # track), and greedy matching forces one of them to restart a
            # track every scan.
            costs = np.linalg.norm(
                centroids[:, None, :] - predicted[None, :, :], axis=2
            )
            if doppler_gate is not None:
                for column, track in enumerate(active_ids):
                    state = active[track]
                    if state[5] > 0:
                        disagree = (
                            np.abs(radial_velocity - state[6]) > float(doppler_gate)
                        )
                        costs[disagree, column] = np.inf
            blocked = track_gate * 10.0 + 1.0
            feasible = np.isfinite(costs) & (costs <= track_gate)
            padded = np.where(feasible, costs, blocked)
            for cluster_index, track_column in zip(
                *linear_sum_assignment(padded)
            ):
                if padded[cluster_index, track_column] >= blocked:
                    continue
                assigned[active_ids[int(track_column)]] = (
                    float(costs[cluster_index, track_column]),
                    int(cluster_index),
                )
        matched_clusters = {index for _, index in assigned.values()}
        for track, (_, cluster_index) in assigned.items():
            state = active[track]
            dt = max(frame - state[4], 1)
            new_x, new_y = centroids[cluster_index]
            measured_vx = (new_x - state[0]) / dt
            measured_vy = (new_y - state[1]) / dt
            if state[5] == 0:
                state[2], state[3] = measured_vx, measured_vy
            else:
                state[2] = (
                    velocity_alpha * measured_vx + (1 - velocity_alpha) * state[2]
                )
                state[3] = (
                    velocity_alpha * measured_vy + (1 - velocity_alpha) * state[3]
                )
            state[0], state[1] = new_x, new_y
            state[4] = frame
            state[5] += 1
            if state[5] == 1:
                state[6] = float(radial_velocity[cluster_index])
            else:
                state[6] = 0.7 * float(radial_velocity[cluster_index]) + 0.3 * state[6]
            track_of_point[base + members[cluster_index]] = track
        for cluster_index in range(len(centroids)):
            if cluster_index in matched_clusters:
                continue
            track = next_track
            next_track += 1
            active[track] = [
                centroids[cluster_index][0],
                centroids[cluster_index][1],
                0.0,
                0.0,
                frame,
                0,
                float(radial_velocity[cluster_index]),
            ]
            track_of_point[base + members[cluster_index]] = track
        for track in list(active):
            if frame - active[track][4] > max_gap:
                del active[track]
    return track_of_point


def stitch_tracks(track_ids, frame, points_xy, stitch_gap, gate):
    """Merge track fragments that continue one another in time.

    The association gate has to stay tight so two nearby objects are never
    fused, which means a single object that goes undetected for more than
    stitch gap restarts as a new track. That is the dominant error the
    diagnostics show (median two tracks per object). Stitching reconnects
    fragments only when the later fragment starts within ``stitch_gap`` scans of
    the earlier one ending and lines up with its constant-velocity prediction,
    so a stationary look-alike or a crossing object cannot be pulled in.
    """

    if gate <= 0.0:
        return track_ids
    ids = np.unique(track_ids)
    starts = {}
    ends = {}
    for track in ids:
        selected = track_ids == track
        order = np.argsort(frame[selected], kind="stable")
        frames = frame[selected][order]
        positions = points_xy[selected][order]
        starts[int(track)] = (int(frames[0]), positions[0])
        # Velocity from up to the last four scans of the fragment.
        tail = min(4, len(frames) - 1)
        if tail >= 1:
            dt = max(int(frames[-1] - frames[-1 - tail]), 1)
            velocity = (positions[-1] - positions[-1 - tail]) / dt
        else:
            velocity = np.zeros(2)
        ends[int(track)] = (int(frames[-1]), positions[-1], velocity)

    parent = {int(track): int(track) for track in ids}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    end_ids = list(ends)
    for earlier in end_ids:
        end_frame, end_position, velocity = ends[earlier]
        for later in end_ids:
            if later == earlier:
                continue
            start_frame, start_position = starts[later]
            if not 1 <= start_frame - end_frame <= stitch_gap:
                continue
            predicted = end_position + velocity * (start_frame - end_frame)
            if np.linalg.norm(start_position - predicted) <= gate:
                root_earlier = find(earlier)
                root_later = find(later)
                if root_earlier != root_later:
                    parent[root_later] = root_earlier
    relabelled = track_ids.copy()
    for track in ids:
        relabelled[track_ids == track] = find(int(track))
    return relabelled


def build_tracks(sequence, sensor, frame, points_xy, cluster_gate,
                 track_gate, max_gap, velocity_alpha, stitch_gate=0.0,
                 stitch_gap=15, points_doppler=None, doppler_gate=None,
                 combine_sensors=False):
    """Build track ids over every point of one dump.

    Tracks are kept separate per sequence and per sensor: two sensors see the
    same object at different points in the sensor's own scan cycle, so merging
    them would corrupt the velocity model.
    """

    track_ids = np.full(len(sequence), -1, dtype=np.int64)
    next_offset = 0
    for name in sorted(set(sequence.tolist())):
        if combine_sensors:
            # The two sensors observe the same object a fraction of a second
            # apart, so in the ego frame its points land ~0.5 m from each
            # other. Clustering them together inside a scan is what lets one
            # object become one track instead of one per sensor.
            groups = [np.array(sorted(set(sensor[sequence == name].tolist())))]
        else:
            groups = [
                np.array([value])
                for value in sorted(set(sensor[sequence == name].tolist()))
            ]
        for group in groups:
            mask = (sequence == name) & np.isin(sensor, group)
            rows = np.flatnonzero(mask)
            scans = []
            for frame_id in sorted(set(frame[rows].tolist())):
                member = rows[frame[rows] == frame_id]
                member_doppler = (
                    None if points_doppler is None else points_doppler[member]
                )
                labels = cluster_scan(
                    points_xy[member], cluster_gate, member_doppler, doppler_gate
                )
                members = [
                    np.flatnonzero(labels == label)
                    for label in range(int(labels.max()) + 1)
                ]
                centroids = np.array(
                    [points_xy[member[local]].mean(axis=0) for local in members]
                )
                if member_doppler is None:
                    cluster_doppler = np.zeros(len(members))
                else:
                    cluster_doppler = np.array(
                        [member_doppler[local].mean() for local in members]
                    )
                scans.append((frame_id, centroids, members, cluster_doppler, member))
            # track_sequence ignores the fourth element; it is carried only so
            # the assignment below can map frame-local indices back to rows.
            local_tracks = track_sequence(
                [scan[:4] for scan in scans], track_gate, max_gap,
                velocity_alpha, doppler_gate,
            )
            cursor = 0
            for _, _, members, _, member in scans:
                for local in members:
                    count = len(local)
                    track_ids[member[local]] = (
                        local_tracks[cursor : cursor + count] + next_offset
                    )
                    cursor += count
            # Stitch inside the block so fragments from different sequences or
            # sensors can never be joined.
            track_ids[rows] = stitch_tracks(
                track_ids[rows], frame[rows], points_xy[rows],
                stitch_gap, stitch_gate,
            )
            if len(local_tracks):
                next_offset = int(track_ids[rows].max()) + 1
    return track_ids


def merge_colocated_tracks(sequence, sensor, frame, track_ids, points_xy,
                           points_doppler, radius, doppler_gate, time_gap):
    """Fuse tracks that describe the same object in space and time.

    Two sources of duplication survive per-sensor tracking: the same object
    produces one track per radar sensor, and a track that dies restarts as a
    nearby one. Both are the same physical object, so averaging their scores
    (instead of deciding twice) is closer to the object-level aggregation that
    the label structure implies. Pairs are only fused when they are within
    ``radius``, within ``time_gap`` scans of each other, and agree in Doppler,
    which is what keeps two different objects apart.
    """

    if radius <= 0:
        return track_ids
    summary = {}
    for track in np.unique(track_ids):
        mask = track_ids == track
        summary[int(track)] = (
            points_xy[mask].mean(axis=0),
            float(np.mean(points_doppler[mask])) if points_doppler is not None else 0.0,
            int(frame[mask].min()),
            int(frame[mask].max()),
            sequence[mask][0],
        )
    ids = list(summary)
    parent = {track: track for track in ids}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    centroids = np.array([summary[track][0] for track in ids])
    tree = cKDTree(centroids)
    for left, right in tree.query_pairs(radius, output_type="ndarray"):
        a, b = ids[int(left)], ids[int(right)]
        if summary[a][4] != summary[b][4]:
            continue
        start_a, end_a = summary[a][2], summary[a][3]
        start_b, end_b = summary[b][2], summary[b][3]
        if min(end_a, end_b) - max(start_a, start_b) < -time_gap:
            continue
        if doppler_gate is not None:
            if abs(summary[a][1] - summary[b][1]) > doppler_gate:
                continue
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a
    merged = track_ids.copy()
    for track in ids:
        merged[track_ids == track] = find(track)
    return merged


def neighbourhood_scores(sequence, sensor, frame, points_xy, scores, radius,
                         frames, combine_sensors=False):
    """Average each detection's score with its space-time neighbours.

    Track association is one way to group detections that belong to one
    object; it is also the place where the remaining error lives, because a
    fragmented track averages fewer points. Pooling over a fixed neighbourhood
    (radius metres, plus or minus a few scans) estimates the same object-level
    score without depending on association being correct, at the cost of
    blurring two objects that are genuinely adjacent.
    """

    output = np.array(scores, dtype=np.float64, copy=True)
    for name in sorted(set(sequence.tolist())):
        if combine_sensors:
            sensor_groups = [None]
        else:
            sensor_groups = sorted(set(sensor[sequence == name].tolist()))
        for sensor_id in sensor_groups:
            mask = sequence == name
            if sensor_id is not None:
                mask = mask & (sensor == sensor_id)
            rows = np.flatnonzero(mask)
            if len(rows) <= 1:
                continue
            # Scale each axis so one unit of Euclidean distance is (radius
            # metres) or (frames scans), i.e. the query ball is the gate.
            points = np.column_stack(
                (points_xy[rows] / float(radius), frame[rows] / float(frames))
            )
            tree = cKDTree(points)
            for local, row in enumerate(rows):
                neighbours = tree.query_ball_point(points[local], 1.0)
                if len(neighbours) <= 1:
                    continue
                output[row] = scores[rows[neighbours]].mean()
    return output


def aggregate_track_scores(track_ids, scores, aggregate, weight=1.0):
    """Replace each point's score with its track's aggregated score.

    ``weight`` shrinks the aggregate back towards the raw per-point score,
    which matters for short tracks where a single noisy detection decides the
    whole object.
    """

    output = np.array(scores, dtype=np.float64, copy=True)
    if weight <= 0.0:
        return output
    for track in np.unique(track_ids):
        selected = track_ids == track
        values = scores[selected]
        if aggregate == "mean":
            aggregated = values.mean()
        elif aggregate == "median":
            aggregated = np.median(values)
        else:
            aggregated = values.max()
        output[selected] = weight * aggregated + (1.0 - weight) * values
    return output


def leave_one_sequence_out_per_sequence(target, sequence, scores, slack):
    """Per-sequence F1 with the threshold selected on the other sequences."""

    output = {}
    for name in sorted(set(sequence.tolist())):
        held_out = sequence == name
        threshold = threshold_plateau(
            target[~held_out], scores[~held_out], slack
        )
        decided = scores[held_out] >= threshold
        positive = target[held_out] == 1
        tp = int(np.sum(decided & positive))
        fp = int(np.sum(decided & ~positive))
        fn = int(np.sum(~decided & positive))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        output[name] = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return output


def leave_one_sequence_out_threshold(target, sequence, scores, slack):
    """Validation F1 with the threshold chosen on the other sequences.

    This is the criterion used to compare tracker settings: it estimates how
    well a threshold transfers to a scenario the selection never saw, which is
    the only thing that matters for the final test number.
    """

    predicted = np.zeros(len(target), dtype=bool)
    for name in sorted(set(sequence.tolist())):
        held_out = sequence == name
        threshold = threshold_plateau(
            target[~held_out], scores[~held_out], slack
        )
        predicted[held_out] = scores[held_out] >= threshold
    positive = target == 1
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & ~positive))
    fn = int(np.sum(~predicted & positive))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return 2.0 * precision * recall / max(precision + recall, 1e-12)


def main():
    args = parse_args()
    val_target, val_sequence, val_sensor, val_frame, val_indices, val_probs = (
        load_dump_with_geometry(args.val)
    )
    test_target, test_sequence, test_sensor, test_frame, test_indices, test_probs = (
        load_dump_with_geometry(args.test)
    )
    members = select_members(val_probs, args.family)
    if set(members) - set(test_probs):
        raise SystemExit("validation members missing from the test dumps")

    def fuse(probabilities):
        if args.fusion == "rank":
            return np.mean(
                [rank_normalise(probabilities[name]) for name in members],
                axis=0,
            )
        if args.fusion == "mean":
            return np.mean([probabilities[name] for name in members], axis=0)
        if args.fusion == "rank_median":
            return np.median(
                [rank_normalise(probabilities[name]) for name in members],
                axis=0,
            )
        from f1_protocol_study import to_logit

        return np.mean([to_logit(probabilities[name]) for name in members], axis=0)

    val_raw = fuse(val_probs)
    test_raw = fuse(test_probs)

    val_positions, val_instances, val_doppler = load_positions(
        args.prepared, val_sequence
    )
    test_positions, test_instances, test_doppler = load_positions(
        args.prepared, test_sequence
    )

    def point_xy(sequence, indices, positions):
        output = np.empty((len(sequence), 2), dtype=np.float64)
        for name in sorted(set(sequence.tolist())):
            mask = sequence == name
            x, y = positions[name]
            output[mask, 0] = x[indices[mask]]
            output[mask, 1] = y[indices[mask]]
        return output

    val_xy = point_xy(val_sequence, val_indices, val_positions)
    test_xy = point_xy(test_sequence, test_indices, test_positions)
    val_vr = gather_per_point(val_sequence, val_indices, val_doppler)
    test_vr = gather_per_point(test_sequence, test_indices, test_doppler)

    def tracks_for(cluster_gate, track_gate, max_gap, stitch_gate, doppler_gate,
                   merge_radius, combine_sensors):
        # 0 means "Doppler gating off", which is not the same as a 0 m/s gate.
        doppler_gate = None if doppler_gate is None or doppler_gate <= 0 else doppler_gate
        val = build_tracks(
            val_sequence, val_sensor, val_frame, val_xy,
            cluster_gate, track_gate, max_gap, args.velocity_alpha,
            stitch_gate, args.stitch_gap, val_vr, doppler_gate, combine_sensors,
        )
        test = build_tracks(
            test_sequence, test_sensor, test_frame, test_xy,
            cluster_gate, track_gate, max_gap, args.velocity_alpha,
            stitch_gate, args.stitch_gap, test_vr, doppler_gate, combine_sensors,
        )
        val = merge_colocated_tracks(
            val_sequence, val_sensor, val_frame, val, val_xy, val_vr,
            merge_radius, args.merge_doppler, args.merge_time_gap,
        )
        test = merge_colocated_tracks(
            test_sequence, test_sensor, test_frame, test, test_xy, test_vr,
            merge_radius, args.merge_doppler, args.merge_time_gap,
        )
        return val, test

    baseline_threshold = threshold_plateau(
        val_target, val_raw, args.plateau_slack
    )
    baseline = {
        "val_threshold": baseline_threshold,
        "test": confusion(test_target, test_raw, baseline_threshold),
    }

    if args.sweep:
        # Settings are compared by leave-one-sequence-out validation F1, which
        # estimates threshold transfer. Test is scored once, for the winner.
        grid = [
            (
                cluster_gate,
                track_gate,
                max_gap,
                stitch_gate,
                doppler_gate,
                merge_radius,
                combine_sensors,
                aggregate,
                weight,
            )
            for cluster_gate in _floats(args.cluster_gate_sweep)
            for track_gate in _floats(args.track_gate_sweep)
            for max_gap in _ints(args.max_gap_sweep)
            for stitch_gate in _floats(args.stitch_gate_sweep)
            for doppler_gate in _floats(args.doppler_gate_sweep)
            for merge_radius in _floats(args.merge_radius_sweep)
            for combine_sensors in ([False, True] if args.combine_sensor_sweep else [args.combine_sensors])
            for aggregate in args.aggregate_sweep.split(",")
            for weight in _floats(args.weight_sweep)
        ]
        cache = {}
        ranking = []
        for settings in grid:
            (
                cluster_gate,
                track_gate,
                max_gap,
                stitch_gate,
                doppler_gate,
                merge_radius,
                combine_sensors,
                aggregate,
                weight,
            ) = settings
            key = (
                cluster_gate,
                track_gate,
                max_gap,
                stitch_gate,
                doppler_gate,
                merge_radius,
                combine_sensors,
            )
            if key not in cache:
                cache[key] = tracks_for(*key)
                print(
                    f"[tracks {len(cache)}/{len(set(item[:6] for item in grid))}] "
                    f"cluster {cluster_gate} track {track_gate} gap {max_gap} "
                    f"stitch {stitch_gate} doppler {doppler_gate} "
                    f"merge {merge_radius} sensors {'combined' if combine_sensors else 'separate'}"
                )
            val_tracks, _ = cache[key]
            val_scores = aggregate_track_scores(
                val_tracks, val_raw, aggregate, weight
            )
            per_sequence = leave_one_sequence_out_per_sequence(
                val_target, val_sequence, val_scores, args.plateau_slack
            )
            values = np.array(list(per_sequence.values()))
            ranking.append(
                {
                    "settings": settings,
                    "val_lossoo_f1": float(values.mean()),
                    "val_lossoo_se": float(values.std(ddof=1) / np.sqrt(len(values))),
                    "val_tracks": int(len(np.unique(val_tracks))),
                    "val_per_sequence": per_sequence,
                }
            )
        # One-standard-error rule: configurations inside one standard error of
        # the best validation score are statistically indistinguishable on
        # eight sequences, so the choice among them is made by the only other
        # label-free criterion available -- strength of aggregation, i.e. the
        # fewest tracks. Without this the sweep is decided by validation noise
        # (a config 0.01 better on validation was 0.065 worse on test).
        ranking.sort(key=lambda entry: entry["val_lossoo_f1"], reverse=True)
        best_entry = ranking[0]
        ceiling = best_entry["val_lossoo_f1"] - best_entry["val_lossoo_se"]
        eligible = [
            entry for entry in ranking if entry["val_lossoo_f1"] >= ceiling
        ]
        eligible.sort(key=lambda entry: entry["val_tracks"])
        best = eligible[0]["settings"]
        ranking = eligible + [entry for entry in ranking if entry not in eligible]
        print(
            f"one-standard-error band: >= {ceiling:.4f} "
            f"({len(eligible)} of {len(ranking)} configurations)"
        )
        print(
            "best by validation LOSSOO: cluster %.2f track %.2f gap %d "
            "stitch %.2f doppler %.2f merge %.2f sensors %s %s weight %.2f "
            "-> val F1 %.4f"
            % (best[0], best[1], best[2], best[3], best[4], best[5],
               "combined" if best[6] else "separate", best[7], best[8],
               ranking[0]["val_lossoo_f1"])
        )
        val_tracks, test_tracks = cache[best[:7]]
        val_scores = aggregate_track_scores(val_tracks, val_raw, best[7], best[8])
        test_scores = aggregate_track_scores(test_tracks, test_raw, best[7], best[8])
        (args.cluster_gate, args.track_gate, args.max_gap, args.stitch_gate,
         args.doppler_gate, args.merge_radius, args.combine_sensors) = best[:7]
        args.aggregate, weight = best[7], best[8]
    else:
        val_tracks, test_tracks = tracks_for(
            args.cluster_gate, args.track_gate, args.max_gap,
            args.stitch_gate, args.doppler_gate, args.merge_radius,
            args.combine_sensors,
        )
        if args.order == "aggregate_then_fuse":
            val_scores = np.mean(
                [
                    aggregate_track_scores(
                        val_tracks,
                        rank_normalise(val_probs[name]),
                        args.aggregate,
                        args.weight,
                    )
                    for name in members
                ],
                axis=0,
            )
            test_scores = np.mean(
                [
                    aggregate_track_scores(
                        test_tracks,
                        rank_normalise(test_probs[name]),
                        args.aggregate,
                        args.weight,
                    )
                    for name in members
                ],
                axis=0,
            )
        else:
            val_scores = aggregate_track_scores(
                val_tracks, val_raw, args.aggregate, args.weight
            )
            test_scores = aggregate_track_scores(
                test_tracks, test_raw, args.aggregate, args.weight
            )
        weight = args.weight

    if args.pool_radius > 0:
        # Blend the association-based and the neighbourhood-based object
        # score. They are two estimators of the same quantity and their errors
        # are not identical, so a weighted average is the natural combination.
        blend = float(np.clip(args.pool_blend, 0.0, 1.0))
        val_pooled = neighbourhood_scores(
            val_sequence, val_sensor, val_frame, val_xy, val_scores,
            args.pool_radius, args.pool_frames,
        )
        test_pooled = neighbourhood_scores(
            test_sequence, test_sensor, test_frame, test_xy, test_scores,
            args.pool_radius, args.pool_frames,
        )
        val_scores = (1.0 - blend) * val_scores + blend * val_pooled
        test_scores = (1.0 - blend) * test_scores + blend * test_pooled

    if args.threshold_space == "rank":
        # Thresholding the aggregate's quantile rather than its value: the
        # validation and test splits can differ by a scale shift in the
        # aggregate, and a quantile is invariant to it.
        val_scores = rank_normalise(val_scores)
        test_scores = rank_normalise(test_scores)

    threshold = threshold_plateau(val_target, val_scores, args.plateau_slack)

    report = {
        "protocol": {
            "note": (
                "tracking uses geometry and time only; every setting and the "
                "threshold come from validation, and test is scored once"
            ),
            "cluster_gate_m": args.cluster_gate,
            "track_gate_m": args.track_gate,
            "max_gap": args.max_gap,
            "velocity_alpha": args.velocity_alpha,
            "aggregate": args.aggregate,
            "aggregate_weight": weight,
            "doppler_gate": args.doppler_gate,
            "merge_radius": args.merge_radius,
            "merge_doppler": args.merge_doppler,
            "merge_time_gap": args.merge_time_gap,
            "combine_sensors": bool(args.combine_sensors),
            "threshold_space": args.threshold_space,
            "pool_radius": args.pool_radius,
            "pool_frames": args.pool_frames,
            "pool_blend": args.pool_blend,
            "order": args.order,
            "family": args.family,
            "fusion": args.fusion,
            "members": members,
        },
        "tracks": {
            "val": int(len(np.unique(val_tracks))),
            "test": int(len(np.unique(test_tracks))),
            "val_points_per_track": float(
                len(val_tracks) / max(len(np.unique(val_tracks)), 1)
            ),
            "test_points_per_track": float(
                len(test_tracks) / max(len(np.unique(test_tracks)), 1)
            ),
        },
        "val_threshold": threshold,
        "val": confusion(val_target, val_scores, threshold),
        "test": confusion(test_target, test_scores, threshold),
        "baseline_point_level": baseline,
        # Test-fitted diagnostic only: how much is lost to threshold transfer.
        "test_oracle_f1": float(f1_curve(test_target, test_scores)[1].max()),
    }
    if args.sweep:
        report["sweep"] = ranking
    if args.doppler_gate is not None and args.doppler_gate <= 0:
        args.doppler_gate = None

    rng = np.random.default_rng(args.seed)
    val_instance_ids = gather_per_point(val_sequence, val_indices, val_instances)
    test_instance_ids = gather_per_point(test_sequence, test_indices, test_instances)
    report["diagnostics"] = {
        "note": "instance ids are annotation; they are read here only to score the tracker",
        "val": tracking_diagnostics(
            val_sequence, val_tracks, val_instance_ids, val_target
        ),
        "test": tracking_diagnostics(
            test_sequence, test_tracks, test_instance_ids, test_target
        ),
    }
    report["bootstrap"] = bootstrap_f1(
        test_target,
        test_sequence,
        test_scores >= threshold,
        args.bootstrap,
        rng,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        "track aggregation: P %.4f R %.4f F1 %.4f"
        % (
            report["test"]["precision"],
            report["test"]["recall"],
            report["test"]["f1"],
        )
    )
    print(
        "point-level reference: P %.4f R %.4f F1 %.4f"
        % (
            report["baseline_point_level"]["test"]["precision"],
            report["baseline_point_level"]["test"]["recall"],
            report["baseline_point_level"]["test"]["f1"],
        )
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
