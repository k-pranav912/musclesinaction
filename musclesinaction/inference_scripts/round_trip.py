"""Evaluate paired pose reconstruction paths on the full MIA validation set."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import torch

from musclesinaction.models.modelemgtopose import TransformerEnc as EmgToPose
from musclesinaction.models.modelposetoemg import TransformerEnc as PoseToEmg

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "musclesinaction/ablation/generalizationpeople"
CHECKPOINTS = ROOT / "pretrained-checkpoints"
ENCODER = CHECKPOINTS / "generalization_new_cond_clean_posetoemg/model_100.pth"
DECODER = CHECKPOINTS / "generalization_new_cond_clean_emgtopose_threed/model_100.pth"
SUBJECTS = tuple(f"Subject{index}" for index in range(10))
CONDITIONS = {subject: (10 - index) / 10 for index, subject in enumerate(SUBJECTS)}
POSE_SHAPE = (30, 25, 3)
PATHS = ("predicted_emg", "measured_emg")


class Clip(NamedTuple):
    subject: str
    exercise: str
    clip_id: str


SMOKE_CLIP = Clip("Subject5", "Running", "288")


def validation_clips():
    clips = []
    for subject in SUBJECTS:
        manifest = SPLITS / f"val_{subject}.txt"
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            prefix, split, owner, exercise, clip_id = Path(line.strip()).parts
            if (prefix, split, owner) != ("MIADatasetOfficial", "val", subject):
                raise ValueError(f"Unexpected clip path in {manifest}: {line}")
            clips.append(Clip(subject, exercise, clip_id))
    if len(clips) != 4777 or len(set(clips)) != len(clips):
        raise ValueError("Expected 4,777 unique validation clips across the ten manifests")
    if {clip.subject for clip in clips} != set(SUBJECTS) or SMOKE_CLIP not in clips:
        raise ValueError("Validation manifests must include all ten subjects and the smoke clip")
    return clips


def load_clip(dataset_root, clip):
    path = dataset_root.joinpath("val", *clip)
    pose = np.load(path / "joints3d.npy", allow_pickle=False)
    emg = np.load(path / "emgvalues.npy", allow_pickle=False)
    if pose.ndim != 3 or pose.shape[1] not in (25, 49):
        raise ValueError(f"{path}: expected 25 or 49 joints, got {pose.shape}")
    pose = pose[:, :25, :]
    if pose.shape != POSE_SHAPE or emg.shape != (30, 8):
        raise ValueError(f"{path}: invalid pose {pose.shape} or EMG {emg.shape} shape")
    if not np.isfinite(pose).all() or not np.isfinite(emg).all():
        raise ValueError(f"{path}: nonfinite pose or EMG")
    return pose, emg


def load_model(model_class, path, device):
    # The bundled checkpoints include argparse namespaces together with the weights.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = model_class(**dict(checkpoint["model_args"], device=str(device)))
    model.load_state_dict(checkpoint["my_model"])
    return model.to(device).eval()


@torch.inference_mode()
def reconstruct(clips, dataset_root, encoder, decoder, device):
    poses, measured = map(np.stack, zip(*(load_clip(dataset_root, clip) for clip in clips)))
    batch_size = len(clips)
    pose_tensor = torch.as_tensor(poses, dtype=torch.float32, device=device)
    measured_tensor = torch.as_tensor(measured, dtype=torch.float32, device=device).transpose(1, 2)
    condition = torch.tensor([[CONDITIONS[clip.subject]] for clip in clips],
                             dtype=torch.float32, device=device)
    predicted = encoder(pose_tensor.flatten(2), condition)
    if predicted.shape != (batch_size, 8, 30) or not torch.isfinite(predicted).all():
        raise ValueError(f"Invalid encoder output for batch starting at {clips[0]}")
    reconstructions = []
    for emg in (predicted, measured_tensor):
        result = decoder(emg, condition).cpu().numpy()
        if result.shape != (batch_size, 30, 75) or not np.isfinite(result).all():
            raise ValueError(f"Invalid decoder output for batch starting at {clips[0]}")
        reconstructions.append(result.reshape(batch_size, *POSE_SHAPE))
    return poses, np.stack(reconstructions, axis=1)


def joint_distances(poses, reconstructions):
    distances = np.linalg.norm(reconstructions.astype(np.float64) - poses[:, None], axis=-1)
    if distances.shape != (len(poses), len(PATHS), 30, 25) or not np.isfinite(distances).all():
        raise ValueError("Expected 750 finite joint distances per clip and path")
    return distances


def write_csv(path, header, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_report(output, clips, poses, reconstructions, distances, smoke, device):
    from musclesinaction.inference_scripts.round_trip_plots import (
        JOINT_NAMES, plot_exercises, plot_joints, plot_overlays, plot_subjects,
    )

    clip_scores = distances.mean(axis=(2, 3))
    subjects = np.array([clip.subject for clip in clips])
    subject_scores = np.stack([clip_scores[subjects == subject].mean(axis=0) for subject in SUBJECTS])
    subject_counts = [int(np.count_nonzero(subjects == subject)) for subject in SUBJECTS]
    joint_scores = np.stack([
        distances[subjects == subject].mean(axis=(0, 2)) for subject in SUBJECTS
    ]).mean(axis=0)
    columns = tuple(f"{path}_mpjpe" for path in PATHS)
    write_csv(output / "clips.csv", (*Clip._fields, "condition", *columns),
              ((*clip, CONDITIONS[clip.subject], *scores) for clip, scores in zip(clips, clip_scores)))
    write_csv(output / "subjects.csv", ("subject", "clip_count", *columns),
              zip(SUBJECTS, subject_counts, *subject_scores.T))
    write_csv(output / "joints.csv", ("joint_index", "joint", *columns),
              ((index, name, *joint_scores[:, index]) for index, name in enumerate(JOINT_NAMES)))
    plot_subjects(output / "subject_boxplots.png", clips, clip_scores, SUBJECTS, subject_counts)
    plot_exercises(output / "subject_exercise_heatmap.png", clips, clip_scores, SUBJECTS)
    plot_joints(output / "joint_errors.png", joint_scores)
    representatives = plot_overlays(
        output / "skeleton_overlays.png", clips, poses, reconstructions, distances, clip_scores,
    )
    summary = {
        "coordinate_units": "model coordinate units",
        "device": str(device),
        "checkpoints": {"pose_to_emg": str(ENCODER.relative_to(ROOT)),
                        "emg_to_pose": str(DECODER.relative_to(ROOT))},
        "clip_count": len(clips),
        "subject_count": len(SUBJECTS),
        "subject_balanced_mpjpe": dict(zip(PATHS, subject_scores.mean(axis=0).tolist())),
        "smoke_check": smoke,
        "representative_clips": representatives,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["subject_balanced_mpjpe"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "MIADatasetOfficial")
    parser.add_argument("--output", type=Path, default=ROOT / "experiment/round_trip")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke-only", action="store_true", help="Check Subject5 / Running / 288")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.smoke_only and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    clips = validation_clips()
    encoder = load_model(PoseToEmg, ENCODER, device)
    decoder = load_model(EmgToPose, DECODER, device)

    def run(batch):
        return reconstruct(batch, args.dataset_root, encoder, decoder, device)

    pose, reconstruction = run([SMOKE_CLIP])
    distances = joint_distances(pose, reconstruction)
    smoke = dict(SMOKE_CLIP._asdict(), condition=CONDITIONS[SMOKE_CLIP.subject],
                 pose_shape_per_path=list(reconstruction.shape[2:]),
                 joint_distances_per_path=distances[0, 0].size,
                 mpjpe=dict(zip(PATHS, distances[0].mean(axis=(1, 2)).tolist())))
    print(f"Smoke check on {device}: {json.dumps(smoke)}", flush=True)
    if args.smoke_only:
        return

    all_poses, all_reconstructions = [], []
    for start in range(0, len(clips), args.batch_size):
        stop = min(start + args.batch_size, len(clips))
        pose, reconstruction = run(clips[start:stop])
        all_poses.append(pose)
        all_reconstructions.append(reconstruction)
        if start // args.batch_size % 25 == 0 or stop == len(clips):
            print(f"Reconstructed {stop:,}/{len(clips):,} validation clips", flush=True)

    poses = np.concatenate(all_poses)
    reconstructions = np.concatenate(all_reconstructions)
    distances = joint_distances(poses, reconstructions)
    if len(distances) != len(clips):
        raise ValueError("Expected one reconstruction per clip for each path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        report = Path(directory) / "report"
        report.mkdir()
        write_report(report, clips, poses, reconstructions, distances, smoke, device)
        report.rename(args.output)
    print(f"Wrote evaluation to {args.output}", flush=True)


if __name__ == "__main__":
    main()
