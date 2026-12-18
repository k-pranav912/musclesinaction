import argparse
from pathlib import Path

from emg_to_pose.predict import CHECKPOINT, predict_to_directory
from musclesinaction.inference_scripts.sequence import subject_condition, validate_output_path


def main():
    parser = argparse.ArgumentParser(description="Predict 25 XYZ joints from eight EMG channels at 10 Hz on CUDA.")
    parser.add_argument("input", type=Path, help="emgvalues.npy or a pose_to_emg CSV")
    parser.add_argument("--output", required=True, type=Path, help="New directory for pose and frame ID arrays")
    parser.add_argument("--condition", required=True, type=subject_condition)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="Trusted EMG-to-pose checkpoint")
    args = parser.parse_args()
    try:
        validate_output_path(args.output)
        predict_to_directory(args.input, args.output, args.condition, args.checkpoint)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"emg-to-pose: {error}\n")


if __name__ == "__main__":
    main()
