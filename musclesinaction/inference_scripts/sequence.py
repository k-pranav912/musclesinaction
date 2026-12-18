"""Common input and window handling for the standalone MIA predictors."""
import argparse
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FPS = 10
WINDOW_SIZE = 30
EMG_CHANNELS = tuple(f"emg_{index}" for index in range(8))


def subject_condition(value):
    try:
        condition = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a subject value from 0.1 to 1.0") from error
    if condition not in {index / 10 for index in range(1, 11)}:
        raise argparse.ArgumentTypeError("Use a subject value from 0.1 to 1.0 in steps of 0.1")
    return condition


def numpy_frame_ids(path, frame_count):
    sidecar = path.with_name("frame_ids.npy")
    return np.load(sidecar, allow_pickle=False) if sidecar.is_file() else np.arange(frame_count)


def window_batches(frame_ids, frame_count):
    if frame_ids.shape != (frame_count,) or not np.issubdtype(frame_ids.dtype, np.integer):
        raise ValueError("Expected one integer frame ID per input frame")
    if np.any(frame_ids < 0) or np.any(frame_ids[1:] <= frame_ids[:-1]):
        raise ValueError("Frame IDs must be nonnegative and strictly increasing")
    breaks = np.flatnonzero(frame_ids[1:] - frame_ids[:-1] != 1) + 1
    edges = [0, *breaks, frame_count]
    starts = [
        start
        for left, right in zip(edges, edges[1:])
        for start in range(left, right - WINDOW_SIZE + 1, WINDOW_SIZE)
    ]
    if not starts:
        raise ValueError("Need at least 30 consecutive frames at 10 Hz")
    offsets = np.arange(WINDOW_SIZE)
    batches = [np.asarray(starts[i:i + 32])[:, None] + offsets for i in range(0, len(starts), 32)]
    return batches, len(breaks)


def load_model(model_class, checkpoint_path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Use musclesinaction-gpu with a visible NVIDIA GPU.")
    # The published checkpoints include a Namespace alongside the weights.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = model_class(**dict(checkpoint["model_args"], device="cuda")).cuda().eval()
    model.load_state_dict(checkpoint["my_model"])
    return model


def input_tensor(values):
    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Input contains nonfinite values")
    return torch.from_numpy(values).cuda()


def check_output(output, expected_shape):
    if output.shape != expected_shape or not np.isfinite(output).all():
        raise ValueError(f"Invalid model output with shape {output.shape}, expected {expected_shape}")


def validate_output_path(output):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {output.parent}")
