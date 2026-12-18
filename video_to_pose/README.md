# Video to 3D pose

Run VIBE on a local video and export one person's 3D joints as NumPy arrays.
Use the `musclesinaction-gpu` Conda environment and FFmpeg with the FFV1 encoder.

From the repository root, set up the pinned VIBE and tracker sources once.
Extraction uses the existing model assets in `musclesinaction/vibe_data/`.

```bash
conda activate musclesinaction-gpu
python -m video_to_pose.setup_vibe
```

Then run extraction. The output must be a new directory.

```bash
python -m video_to_pose path/to/input.mp4 --output extracted_pose
```

- `extracted_pose/joints3d.npy` contains `[frames, 49, 3]` VIBE joint coordinates in the original joint order.
- `extracted_pose/frame_ids.npy` contains the corresponding zero-based frame indices on the resampled 10 fps video timeline. Divide each index by 10 for seconds. Keep this file alongside the joints to preserve tracking gaps.

If multiple tracks remain, the command lists their IDs. Rerun with
`--track-id <id>` to choose one. A single track is selected automatically.

For the separate pose-to-EMG step, see the [prediction walkthrough](../pose_to_emg/README.md).
