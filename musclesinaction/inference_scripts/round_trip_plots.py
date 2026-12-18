"""Figures for the MIA validation reconstruction report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

JOINT_NAMES = (
    "Nose", "Neck", "R shoulder", "R elbow", "R wrist", "L shoulder", "L elbow",
    "L wrist", "Mid-hip", "R hip", "R knee", "R ankle", "L hip", "L knee",
    "L ankle", "R eye", "L eye", "R ear", "L ear", "L big toe", "L small toe",
    "L heel", "R big toe", "R small toe", "R heel",
)
# OpenPose BODY_25 connections in the dataset's joint order.
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8),
    (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14),
    (0, 15), (15, 17), (0, 16), (16, 18), (14, 19), (19, 20), (14, 21),
    (11, 22), (22, 23), (11, 24),
)
LABELS = ("Predicted EMG", "Measured EMG")
COLORS = ("#286baf", "#ac5b17")
UNITS = "model coordinate units"


def save_figure(fig, path):
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def plot_subjects(path, clips, clip_scores, subjects, counts):
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    positions = np.arange(len(subjects))
    owners = np.array([clip.subject for clip in clips])
    for index, color in enumerate(COLORS):
        ax.boxplot(
            [clip_scores[owners == subject, index] for subject in subjects],
            positions=positions + (-0.18 if index == 0 else 0.18),
            widths=0.30, patch_artist=True, manage_ticks=False,
            boxprops={"facecolor": color, "alpha": 0.25, "edgecolor": color},
            medianprops={"color": color, "linewidth": 2},
            whiskerprops={"color": color}, capprops={"color": color},
            flierprops={"marker": ".", "markersize": 2, "alpha": 0.35,
                        "markeredgecolor": color},
        )
    ax.set_xticks(positions, [f"{subject}\nn={count:,}" for subject, count in zip(subjects, counts)])
    ax.set(title="Clip-level pose reconstruction by subject", ylabel=f"MPJPE ({UNITS})")
    ax.legend(handles=[Patch(facecolor=color, alpha=0.50, label=label)
                       for label, color in zip(LABELS, COLORS)])
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, path)


def plot_exercises(path, clips, clip_scores, subjects):
    exercises = sorted({clip.exercise for clip in clips})
    scores = np.full((len(subjects), len(exercises)), np.nan)
    counts = np.zeros(scores.shape, dtype=int)
    owners = np.array([clip.subject for clip in clips])
    movements = np.array([clip.exercise for clip in clips])
    for row, subject in enumerate(subjects):
        for column, exercise in enumerate(exercises):
            matches = (owners == subject) & (movements == exercise)
            counts[row, column] = matches.sum()
            if counts[row, column]:
                scores[row, column] = clip_scores[matches, 0].mean()

    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="#e8ebef")
    image = ax.imshow(scores, cmap=cmap, aspect="auto")
    for (row, column), score in np.ndenumerate(scores):
        if counts[row, column]:
            ax.text(column, row, f"{score:.3f}\n({counts[row, column]})",
                    ha="center", va="center", fontsize=7,
                    color="white" if image.norm(score) < 0.55 else "#171717")
    ax.set_xticks(range(len(exercises)), exercises, rotation=40, ha="right")
    ax.set_yticks(range(len(subjects)), subjects)
    ax.set_title("Mean round-trip MPJPE by subject and exercise\nParentheses show clip counts")
    fig.colorbar(image, ax=ax, label=f"MPJPE ({UNITS})", shrink=0.85)
    save_figure(fig, path)


def plot_joints(path, joint_scores):
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    positions = np.arange(len(JOINT_NAMES))
    for index, (label, color) in enumerate(zip(LABELS, COLORS)):
        ax.bar(positions + (-0.18 if index == 0 else 0.18), joint_scores[index],
               width=0.36, color=color, label=label)
    ax.set_xticks(positions, JOINT_NAMES, rotation=45, ha="right")
    ax.set(title="Pose reconstruction error by joint, weighted equally across subjects",
           ylabel=f"Mean joint error ({UNITS})")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    save_figure(fig, path)


def draw_skeleton(ax, points, color, label, linestyle):
    for left, right in BONES:
        ax.plot(*points[[left, right]].T, color=color, linestyle=linestyle, linewidth=1.3)
    ax.scatter(*points.T, color=color, s=11, label=label, depthshade=False)


def plot_overlays(path, clips, poses, reconstructions, distances, clip_scores):
    ranked = np.argsort(clip_scores[:, 0], kind="stable")
    selected = (ranked[0], ranked[len(ranked) // 2], ranked[-1])
    frames = distances[list(selected), 0].mean(axis=-1).argmax(axis=-1)
    originals = poses[list(selected), frames]
    round_trips = reconstructions[list(selected), 0, frames]
    points = np.concatenate((originals, round_trips)).reshape(-1, 3)
    lower, upper = points.min(axis=0), points.max(axis=0)
    padding = 0.06 * (upper - lower).max()
    lower, upper = lower - padding, upper + padding

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), subplot_kw={"projection": "3d"})
    fig.suptitle("Round-trip skeletons at each selected clip’s highest-error frame", y=0.96)
    examples = []
    for ax, rank, index, frame, original, predicted in zip(
        axes, ("Low", "Median", "High"), selected, frames, originals, round_trips
    ):
        clip = clips[index]
        frame_mpjpe = float(distances[index, 0, frame].mean())
        draw_skeleton(ax, original, "#222222", "Original", "-")
        draw_skeleton(ax, predicted, COLORS[0], "Round trip", "--")
        ax.set(xlim=(lower[0], upper[0]), ylim=(upper[1], lower[1]), zlim=(lower[2], upper[2]),
               xlabel="X", ylabel="Y", zlabel="Z")
        ax.set_box_aspect(upper - lower)
        ax.set_proj_type("ortho")
        ax.view_init(elev=13, azim=80, vertical_axis="y")
        ax.set_title(f"{rank}  |  {clip.subject} / {clip.exercise} / {clip.clip_id}\n"
                     f"Clip {clip_scores[index, 0]:.3f}  ·  Frame {frame} {frame_mpjpe:.3f}",
                     fontsize=10)
        examples.append(dict(clip._asdict(), rank=rank.lower(), frame_index=int(frame),
                             clip_mpjpe=float(clip_scores[index, 0]), frame_mpjpe=frame_mpjpe))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False)
    fig.text(0.5, 0.09, f"Axes and MPJPE in {UNITS} · Frame indices start at zero",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.14, top=0.84, wspace=0.01)
    save_figure(fig, path)
    return examples
