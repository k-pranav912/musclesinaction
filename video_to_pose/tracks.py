"""Read a single track from an upstream VIBE export."""
import joblib
import numpy as np

FPS = 10


def read_track(path, track_id=None):
    tracks = joblib.load(path)
    if not tracks:
        raise ValueError("VIBE found no usable tracks")
    if track_id is None:
        if len(tracks) != 1:
            raise ValueError(f"Select --track-id from {list(tracks)}")
        track_id = next(iter(tracks))
    if track_id not in tracks:
        raise ValueError(f"Track {track_id} not found. Available tracks: {list(tracks)}")
    track = tracks[track_id]
    return np.asarray(track["joints3d"]), np.asarray(track["frame_ids"]), track_id
