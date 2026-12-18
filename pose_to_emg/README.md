# Pose to EMG

Predict eight EMG channels from an existing MIA or VIBE 3D joint array.
Run from the repository root in `musclesinaction-gpu`.

```bash
conda activate musclesinaction-gpu
python -m pose_to_emg extracted_pose/joints3d.npy --condition 0.5 --output predicted_emg.csv
```

The input is a NumPy array with shape `[frames, 25 or 49, 3]` at 10 Hz. The
model uses the first 25 joints. For video, first use [video_to_pose](../video_to_pose/README.md).
Keep its `frame_ids.npy` next to the joints to retain the original timeline.
Without that file, frames are numbered consecutively from zero.

The CSV contains `frame`, `time_s`, `condition`, and `emg_0` through
`emg_7` in checkpoint order. The model uses complete 30-frame windows and
starts a new window series after each tracking gap. Partial windows are omitted.

Use a condition from 1.0 (Subject0) down to 0.1 (Subject9) in increments of
0.1. For an unseen person, the condition selects a training profile. The
published CUDA checkpoint is used by default. Use `--checkpoint` only with
a trusted MIA checkpoint.

To test the known fixture, use
`MIADatasetOfficial/val/Subject5/Running/288/joints3d.npy` and condition `0.5`.
It produces 30 data rows. The CSV can be fed into [emg_to_pose](../emg_to_pose/README.md).
