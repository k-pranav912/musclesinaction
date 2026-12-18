# EMG to pose

Predict 3D pose from eight EMG channels at 10 Hz using the published
EMG-to-pose checkpoint in `musclesinaction-gpu`. Run from the repository root.

```bash
conda activate musclesinaction-gpu
python -m emg_to_pose MIADatasetOfficial/val/Subject5/Running/288/emgvalues.npy \
  --condition 0.5 --output reconstructed_pose
```

The input can be a NumPy array with shape `[frames, 8]` in MIA channel order
and scale, or a CSV with `frame` and `emg_0` through `emg_7` columns.
[pose_to_emg](../pose_to_emg/README.md) produces a compatible CSV. The explicit
`--condition` controls inference. To reuse the profile from a predicted CSV,
pass the same value. Use `--checkpoint` only with a trusted MIA checkpoint.

The new output directory contains `joints3d.npy` with shape
`[predicted_frames, 25, 3]` and `frame_ids.npy` with the source frame indices.
CSV frame IDs come from the `frame` column. For NumPy input, frame IDs come from
an adjacent `frame_ids.npy` if present, or start at zero. The model uses
complete 30-frame windows and skips partial windows and tracking gaps.
