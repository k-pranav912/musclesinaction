"""Run VIBE on the 10 fps timeline used by pose-to-EMG inference."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from video_to_pose.setup_vibe import VENDOR
from video_to_pose.tracks import FPS, read_track

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "musclesinaction/vibe_data"
REQUIRED_ASSETS = (
    "SMPL_NEUTRAL.pkl", "J_regressor_extra.npy", "smpl_mean_params.npz",
    "spin_model_checkpoint.pth.tar", "vibe_model_wo_3dpw.pth.tar", "yolov3.weights",
)


def extract(video, output):
    if not video.is_file():
        raise ValueError(f"Video does not exist: {video}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {output.parent}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for VIBE")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required on PATH")
    if any(not (VENDOR / path).exists() for path in
           ("VIBE/demo.py", "tracker/multi_person_tracker", "yolo/yolov3")):
        raise RuntimeError("Run python -m video_to_pose.setup_vibe first")
    missing = [name for name in REQUIRED_ASSETS if not (ASSETS / name).is_file()]
    if missing:
        raise ValueError(f"Missing VIBE assets under {ASSETS}: {', '.join(missing)}")

    with TemporaryDirectory(prefix="mia-vibe-") as directory:
        work = Path(directory)
        resampled = work / "resampled.mkv"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(video.resolve()),
            "-map", "0:v:0", "-vf", f"setpts=PTS-STARTPTS,fps={FPS}",
            "-an", "-c:v", "ffv1", str(resampled),
        ], check=True)

        (work / "data").mkdir()
        (work / "data/vibe_data").symlink_to(ASSETS, target_is_directory=True)
        env = os.environ.copy()
        source_dirs = [str(VENDOR / name) for name in ("tracker", "yolo")]
        if env.get("PYTHONPATH"):
            source_dirs.append(env["PYTHONPATH"])
        env.update(
            PYTHONPATH=os.pathsep.join(source_dirs),
            MIA_VIBE_YOLO_WEIGHTS=str(ASSETS / "yolov3.weights"),
            TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        # The child only loads the local pretrained checkpoints checked above.
        subprocess.run([
            sys.executable, str(VENDOR / "VIBE/demo.py"),
            "--vid_file", str(resampled), "--output_folder", str(work / "output"),
            "--no_render", "--tracker_batch_size", "8", "--vibe_batch_size", "32",
        ], cwd=work, env=env, check=True)
        result = work / "output" / resampled.name / "vibe_output.pkl"
        with result.open("rb") as source, output.open("xb") as destination:
            shutil.copyfileobj(source, destination)
    print(f"Wrote VIBE tracks to {output}")


def extract_arrays(video, output, track_id=None):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {output.parent}")

    with TemporaryDirectory(prefix="mia-video-to-pose-") as directory:
        tracks = Path(directory) / "vibe_output.pkl"
        extract(video, tracks)
        joints, frame_ids, selected_id = read_track(tracks, track_id)

    if joints.ndim != 3 or joints.shape[1:] != (49, 3) or not np.isfinite(joints).all():
        raise ValueError(f"Expected finite VIBE joints with shape [frames, 49, 3], got {joints.shape}")
    if (frame_ids.shape != (len(joints),)
            or not np.issubdtype(frame_ids.dtype, np.integer)
            or np.any(frame_ids < 0)
            or np.any(frame_ids[1:] <= frame_ids[:-1])):
        raise ValueError("Expected one nonnegative, strictly increasing integer frame ID per pose")

    output.mkdir()
    np.save(output / "joints3d.npy", joints, allow_pickle=False)
    np.save(output / "frame_ids.npy", frame_ids, allow_pickle=False)
    print(f"Wrote {len(joints)} frames at {FPS} fps for track {selected_id} to {output}")
