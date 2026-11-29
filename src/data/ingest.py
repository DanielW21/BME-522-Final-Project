"""Load CalMS21 videos using one shared identity-grouped development split."""

import csv
import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.data.preprocessing import LABEL_NAMES, get_video_arrays, iter_videos
from src.features import FEATURE_SETS, extract_pose_features


def iter_training_videos(training_json):
    """Yield one video payload at a time from the annotated Task 1 training file."""
    yield from iter_videos(training_json)
COORDINATE_NAMES = [
    f"{mouse}_{axis}_{part}"
    for mouse in ("resident", "intruder")
    for axis in ("x", "y")
    for part in ("nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail_base")
]


def read_split_manifest(manifest_path):
    """Read and validate a saved CSV video split."""
    assignments = {}
    with Path(manifest_path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not {"video_id", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("The split CSV must have video_id and split columns.")
        for row in reader:
            video_id = row["video_id"].strip()
            split = row["split"].strip()
            if not video_id or split not in ("train", "validation"):
                raise ValueError(f"Invalid split row: {row}")
            if video_id in assignments:
                raise ValueError(f"Duplicate video ID in split CSV: {video_id}")
            assignments[video_id] = split
    if not assignments:
        raise ValueError(f"The split CSV is empty: {manifest_path}")
    if set(assignments.values()) != {"train", "validation"}:
        raise ValueError("The split must contain both train and validation videos.")
    return assignments


def create_validation_assignments(
    training_json, random_seed, validation_split, split_candidates
):
    """Choose a fixed identity-grouped split with representative class and frame shares."""
    video_ids = []
    identity_ids = []
    frame_counts = []
    class_counts = []
    for video_id, payload in iter_training_videos(training_json):
        labels = np.asarray(payload["annotations"], dtype=np.int64)
        video_ids.append(video_id)
        identity_ids.append(re.search(r"mouse\d+", video_id).group())
        frame_counts.append(len(labels))
        class_counts.append(np.bincount(labels, minlength=len(LABEL_NAMES)))

    order = np.argsort(video_ids)
    video_ids = np.asarray(video_ids, dtype=object)[order]
    identity_ids = np.asarray(identity_ids, dtype=object)[order]
    frame_counts = np.asarray(frame_counts)[order]
    class_counts = np.stack(class_counts)[order]
    overall_share = class_counts.sum(axis=0) / class_counts.sum()

    splitter = GroupShuffleSplit(
        n_splits=split_candidates,
        test_size=validation_split,
        random_state=random_seed,
    )
    best_score = np.inf
    best_validation_indices = None
    for train_indices, validation_indices in splitter.split(
        np.arange(len(video_ids)), groups=identity_ids
    ):
        train_counts = class_counts[train_indices].sum(axis=0)
        validation_counts = class_counts[validation_indices].sum(axis=0)
        if (train_counts == 0).any() or (validation_counts == 0).any():
            continue

        train_share = train_counts / train_counts.sum()
        validation_share = validation_counts / validation_counts.sum()
        class_error = (
            np.abs(train_share - overall_share) / overall_share
        ).mean()
        class_error += (
            np.abs(validation_share - overall_share) / overall_share
        ).mean()
        frame_error = abs(
            frame_counts[validation_indices].sum() / frame_counts.sum()
            - validation_split
        ) / validation_split
        score = class_error + frame_error
        if score < best_score:
            best_score = score
            best_validation_indices = validation_indices

    assignments = {video_id: "train" for video_id in video_ids}
    for index in best_validation_indices:
        assignments[video_ids[index]] = "validation"

    return assignments


def write_split_manifest(assignments, manifest_path):
    """Write one video ID and split assignment per CSV row."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["video_id", "split"])
        writer.writeheader()
        for video_id in sorted(assignments):
            writer.writerow({"video_id": video_id, "split": assignments[video_id]})
    return assignments


def ensure_split_manifest(
    training_json, manifest_path, random_seed=42, validation_split=0.2, split_candidates=500
):
    """Reuse the saved split or create an identity-grouped, class-balanced split."""
    manifest_path = Path(manifest_path)
    if manifest_path.is_file():
        return read_split_manifest(manifest_path)

    assignments = create_validation_assignments(
        training_json, random_seed, validation_split, split_candidates
    )
    return write_split_manifest(assignments, manifest_path)


def _assemble_split_parts(parts, feature_names):
    """Combine per-video arrays while preserving video-to-frame group IDs."""
    result = {}
    for split_name, videos in parts.items():
        videos = sorted(videos, key=lambda video: video[0])
        if not videos:
            raise ValueError(f"No videos assigned to {split_name}.")
        result[f"X_{split_name}"] = np.concatenate([video[1] for video in videos])
        result[f"y_{split_name}"] = np.concatenate([video[2] for video in videos])
        result[f"{split_name}_video_ids"] = [video[0] for video in videos]
        result[f"{split_name}_groups"] = np.concatenate(
            [np.full(len(video[2]), index, dtype=np.int64) for index, video in enumerate(videos)]
        )
    result["feature_names"] = list(feature_names)
    return result


def load_development_data(training_json, manifest_path, feature_set="spatial_motion", feature_json=None):
    """Return one feature set, aligned labels, and video groups for the saved split."""
    assignments = read_split_manifest(manifest_path)
    if feature_set == "coordinates":
        feature_names = COORDINATE_NAMES
    else:
        feature_names = FEATURE_SETS[feature_set]
    uses_treba = feature_set in ("treba", "spatial_motion_treba")
    if uses_treba and feature_json is None:
        raise ValueError(f"feature_json is required for {feature_set}.")

    # Reject an existing manifest that places the same mouse identity on both sides.
    identity_splits = {}
    for video_id, split in assignments.items():
        identity = re.search(r"mouse\d+", video_id)
        if identity is None:
            raise ValueError(f"Missing mouse identity token in {video_id}.")
        if identity.group() in identity_splits and identity_splits[identity.group()] != split:
            raise ValueError("A mouse identity group appears in both training and validation.")
        identity_splits[identity.group()] = split

    parts = {"train": [], "validation": []}
    labels_by_video = {}
    spatial_by_video = {}
    for video_id, payload in iter_videos(training_json):
        if video_id in labels_by_video or video_id not in assignments:
            raise ValueError(f"Unexpected or duplicate pose video: {video_id}")
        keypoints, _, labels = get_video_arrays(payload, video_id)
        labels_by_video[video_id] = labels
        if feature_set == "treba":
            continue  # Join these labels to the separate feature file below.
        if feature_set == "coordinates":
            X = keypoints.reshape(len(labels), 28).copy()
            X[~np.isfinite(X)] = np.nan
        else:
            features = extract_pose_features(keypoints)
            pose_names = FEATURE_SETS["spatial_motion"] if uses_treba else feature_names
            X = np.column_stack([features[name] for name in pose_names]).astype(np.float32)
        if uses_treba:
            spatial_by_video[video_id] = X
        else:
            parts[assignments[video_id]].append((video_id, X, labels))
    if set(labels_by_video) != set(assignments):
        raise ValueError("Split manifest and pose dataset must contain exactly the same videos.")

    if uses_treba:
        found = set()
        for video_id, payload in iter_videos(feature_json):
            if video_id in found or video_id not in labels_by_video:
                raise ValueError(f"Unexpected or duplicate TREBA video: {video_id}")
            labels = labels_by_video[video_id]
            X = np.asarray(payload["features"], dtype=np.float32)
            if X.shape != (len(labels), 32) or not np.isfinite(X).all():
                raise ValueError(f"Invalid or misaligned TREBA features in {video_id}.")
            if feature_set == "spatial_motion_treba":
                X = np.column_stack([spatial_by_video[video_id], X])
            parts[assignments[video_id]].append((video_id, X, labels))
            found.add(video_id)
        if found != set(assignments):
            raise ValueError("Split manifest and TREBA dataset must contain exactly the same videos.")

    return _assemble_split_parts(parts, feature_names)


def load_treba_development_data(training_json, feature_json, manifest_path):
    """Preserve the existing TREBA loader API through the shared implementation."""
    return load_development_data(training_json, manifest_path, "treba", feature_json)


def make_grouped_folds(y, groups, n_splits=3, random_seed=42):
    """Create reusable stratified video-group folds and report their class coverage."""
    y, groups = np.asarray(y), np.asarray(groups)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    folds = list(splitter.split(np.zeros(len(y)), y, groups))
    for index, (train, validation) in enumerate(folds, start=1):
        if set(np.unique(y[train])) != {0, 1, 2, 3} or set(np.unique(y[validation])) != {0, 1, 2, 3}:
            raise ValueError(f"CV fold {index} lacks a behavior; reduce CV_FOLDS or revise the split.")
        print(f"CV fold {index}: held-out class counts {np.bincount(y[validation], minlength=4).tolist()}")
    return folds
