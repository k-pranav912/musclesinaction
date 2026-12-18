import argparse
from pathlib import Path

from musclesinaction.inference_scripts.sequence import subject_condition, validate_output_path
from pose_to_emg.predict import CHECKPOINT, predict_to_csv


def main():
    parser = argparse.ArgumentParser(description="Predict eight EMG channels from 3D pose at 10 Hz on CUDA.")
    parser.add_argument("input", type=Path, help="joints3d.npy")
    parser.add_argument("--output", required=True, type=Path, help="Path to a new CSV")
    parser.add_argument("--condition", required=True, type=subject_condition)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="Trusted pose-to-EMG checkpoint")
    args = parser.parse_args()
    try:
        validate_output_path(args.output)
        predict_to_csv(args.input, args.output, args.condition, args.checkpoint)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"pose-to-emg: {error}\n")


if __name__ == "__main__":
    main()
