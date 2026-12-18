import argparse
from pathlib import Path
import subprocess

from video_to_pose.extract import extract_arrays


def main():
    parser = argparse.ArgumentParser(description="Extract 3D VIBE joints from a local video at 10 fps.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for the NumPy arrays")
    parser.add_argument("--track-id", type=int, help="VIBE track ID when the video contains several tracks")
    args = parser.parse_args()
    try:
        extract_arrays(args.video, args.output, args.track_id)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"video-to-pose: {error}\n")


if __name__ == "__main__":
    main()
