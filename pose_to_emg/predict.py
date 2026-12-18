"""Predict EMG from MIA-format or VIBE NumPy pose arrays."""
import csv

import numpy as np
import torch

from musclesinaction.inference_scripts.sequence import (
    EMG_CHANNELS, FPS, ROOT, WINDOW_SIZE, check_output, input_tensor, load_model,
    numpy_frame_ids, window_batches,
)
from musclesinaction.models.modelposetoemg import TransformerEnc

CHECKPOINT = ROOT / "pretrained-checkpoints/generalization_new_cond_clean_posetoemg/model_100.pth"


@torch.inference_mode()
def predict_to_csv(pose_path, output, condition, checkpoint=CHECKPOINT):
    if pose_path.suffix != ".npy":
        raise ValueError("Expected a joints3d.npy file. Use video_to_pose to extract joints from video.")
    joints = np.load(pose_path, allow_pickle=False)
    if joints.ndim != 3 or joints.shape[1:] not in ((25, 3), (49, 3)):
        raise ValueError(f"Expected [frames, 25 or 49, 3] pose coordinates, got {joints.shape}")
    frame_ids = numpy_frame_ids(pose_path, len(joints))
    batches, gaps = window_batches(frame_ids, len(joints))
    pose = input_tensor(joints[:, :25, :].reshape(-1, 75))
    model = load_model(TransformerEnc, checkpoint)

    predictions = []
    for indices in batches:
        batch = pose[torch.as_tensor(indices, device=pose.device)]
        subject = torch.full((len(batch), 1), condition, device=batch.device)
        emg = model(batch, subject).transpose(1, 2).cpu().numpy()
        check_output(emg, (len(batch), WINDOW_SIZE, len(EMG_CHANNELS)))
        predictions.append(emg.reshape(-1, len(EMG_CHANNELS)))
    frames = np.concatenate([frame_ids[indices].ravel() for indices in batches])
    with output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "time_s", "condition", *EMG_CHANNELS))
        for frame, values in zip(frames, np.concatenate(predictions)):
            writer.writerow((frame, f"{frame / FPS:.1f}", condition, *values))
    print(f"Wrote {len(frames)} rows to {output}. Tracking gaps: {gaps}. "
          f"Frames outside complete windows: {len(frame_ids) - len(frames)}.")
