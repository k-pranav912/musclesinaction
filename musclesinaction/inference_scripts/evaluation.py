"""Shared logging and nearest-neighbor evaluation for inference examples."""
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch

from musclesinaction.configs.args import inference_args


def setup_logging(args):
    log_dir = Path(args.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "args_inference.json").write_text(json.dumps(vars(args), indent=2))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_dir / (args.name + ".log")), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def retrieval_splits(train, val, grouping):
    if grouping == "id_exercises":
        for val_split in sorted(val.parent.glob(val.stem + "_Subject[0-9].txt")):
            subject = val_split.stem.rsplit("_", 1)[1]
            yield train.with_name(f"train{subject}.txt"), val_split
    elif grouping == "id_people":
        subject = val.stem[3:]
        for val_split in sorted(val.parent.glob(f"val*_{subject}.txt")):
            yield train, val_split
    elif grouping == "ood_exercises":
        for val_split in sorted(val.parent.glob(val.stem + "_Subject[0-9]*.txt")):
            subject = val_split.stem.rsplit("_", 1)[1]
            yield train.with_name(f"{train.stem}_{subject}.txt"), val_split
    else:
        yield train, val


def load_arrays(split, args):
    samples = [Path(line) for line in split.read_text().splitlines() if line.strip()]
    if not samples:
        raise ValueError(f"Empty split: {split}")
    count = max(1, int(len(samples) * float(args.percent)))
    dimensions = 3 if args.threed == "True" else 2
    emg_file = "emgvaluesstd.npy" if args.std == "True" else "emgvalues.npy"
    poses, emg = [], []
    for sample in samples[:count]:
        poses.append(np.load(sample / f"joints{dimensions}d.npy")[:, :25, :])
        emg.append(np.load(sample / emg_file))
    return tuple(torch.from_numpy(np.stack(values)).to(args.device) for values in (poses, emg))


def run_retrieval(predemg, grouping=None):
    args = inference_args()
    args.predemg = str(predemg)
    logger = setup_logging(args)
    train, val = Path(args.data_path_train), Path(args.data_path_val)
    splits = list(retrieval_splits(train, val, grouping))
    if not splits:
        raise ValueError(f"No matching retrieval splits for {val}")

    total_error, total_values, total_samples = 0.0, 0, 0
    previous_train = None
    feature, target = (0, 1) if predemg else (1, 0)
    for train_split, val_split in splits:
        logger.info("Retrieving from %s for %s", train_split, val_split)
        if train_split != previous_train:
            train_data = load_arrays(train_split, args)
            train_features = train_data[feature].flatten(1).double()
            previous_train = train_split
        val_data = load_arrays(val_split, args)
        val_features = val_data[feature].flatten(1).double()
        # Chunk the distance matrix so memory stays bounded for the full split.
        for start in range(0, len(val_features), 64):
            stop = start + 64
            distances = torch.cdist(val_features[start:stop], train_features)
            indices = distances.argmin(dim=1)
            difference = train_data[target][indices] - val_data[target][start:stop]
            errors = difference.square() if predemg else difference.norm(dim=-1)
            total_error += errors.sum(dtype=torch.float64).item()
            total_values += errors.numel()
            total_samples += indices.numel()
    result = total_error / total_values
    logger.info("%s: %.8f (%d samples)",
                "RMSE" if predemg else "Mean joint error",
                math.sqrt(result) if predemg else result, total_samples)
