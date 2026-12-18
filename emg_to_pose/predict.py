"""Predict 3D pose from eight EMG channels in model order."""
import csv

import numpy as np
import torch

from musclesinaction.inference_scripts.sequence import (
    EMG_CHANNELS, ROOT, WINDOW_SIZE, check_output, input_tensor, load_model,
    numpy_frame_ids, window_batches,
)
from musclesinaction.models.modelemgtopose import TransformerEnc

CHECKPOINT = ROOT / "pretrained-checkpoints/generalization_new_cond_clean_emgtopose_threed/model_100.pth"


def load_emg(path):
    if path.suffix == ".npy":
        emg = np.load(path, allow_pickle=False)
        frame_ids = numpy_frame_ids(path, len(emg) if emg.ndim else 0)
    elif path.suffix == ".csv":
        with path.open(newline="") as file:
            reader = csv.DictReader(file)
            missing = set(("frame", *EMG_CHANNELS)) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
            rows = list(reader)
        try:
            frame_ids = np.asarray([int(row["frame"]) for row in rows], dtype=np.int64)
            emg = np.asarray([[float(row[name]) for name in EMG_CHANNELS] for row in rows])
        except (TypeError, ValueError) as error:
            raise ValueError("CSV rows require integer frame IDs and eight numeric EMG values") from error
    else:
        raise ValueError("Expected an EMG .npy file or a pose_to_emg CSV")
    if emg.ndim != 2 or emg.shape[1] != len(EMG_CHANNELS):
        raise ValueError(f"Expected [frames, 8] EMG values, got {emg.shape}")
    return emg, frame_ids


@torch.inference_mode()
def predict_to_directory(emg_path, output, condition, checkpoint=CHECKPOINT):
    emg, frame_ids = load_emg(emg_path)
    batches, gaps = window_batches(frame_ids, len(emg))
    values = input_tensor(emg)
    model = load_model(TransformerEnc, checkpoint)

    predictions = []
    for indices in batches:
        batch = values[torch.as_tensor(indices, device=values.device)].transpose(1, 2)
        subject = torch.full((len(batch), 1), condition, device=batch.device)
        pose = model(batch, subject).cpu().numpy()
        check_output(pose, (len(batch), WINDOW_SIZE, 75))
        predictions.append(pose.reshape(-1, 25, 3))
    frames = np.concatenate([frame_ids[indices].ravel() for indices in batches])
    output.mkdir()
    np.save(output / "joints3d.npy", np.concatenate(predictions), allow_pickle=False)
    np.save(output / "frame_ids.npy", frames, allow_pickle=False)
    print(f"Wrote {len(frames)} poses to {output}. Tracking gaps: {gaps}. "
          f"Frames outside complete windows: {len(frame_ids) - len(frames)}.")
