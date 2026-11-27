"""Evaluate the EMG-to-pose Transformer on a validation split."""
import inspect

import torch
from tqdm import tqdm

from musclesinaction.configs.args import inference_args
from musclesinaction.dataloader.data import create_val_data_loaders
from musclesinaction.inference_scripts.evaluation import setup_logging
from musclesinaction.models.modelemgtopose import TransformerEnc


@torch.no_grad()
def main(args):
    logger = setup_logging(args)
    device = torch.device(args.device)
    torch.manual_seed(int(args.seed))
    load_options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        # The published checkpoint contains configuration objects alongside tensors.
        load_options["weights_only"] = False
    logger.info("Loading weights from %s", args.resume)
    checkpoint = torch.load(args.resume, **load_options)
    model_args = dict(checkpoint["model_args"], device=args.device)
    if model_args["threed"] != args.threed:
        raise ValueError("The checkpoint and --threed must have the same pose dimensionality")
    model = TransformerEnc(**model_args).to(device)
    model.load_state_dict(checkpoint["my_model"])
    model.eval()

    _, loader, _, _, _ = create_val_data_loaders(args, logger)
    key = "3dskeleton" if args.threed == "True" else "2dskeleton"
    total_error, total_joints = 0.0, 0
    for batch in tqdm(loader):
        target = batch[key].to(device)
        predicted = model(batch["emg_values"].to(device), batch["condval"].to(device))
        error = (predicted.reshape_as(target) - target).norm(dim=-1)
        total_error += error.sum().item()
        total_joints += error.numel()
    if not total_joints:
        raise ValueError("No validation samples were evaluated")
    logger.info("Mean joint error: %.8f", total_error / total_joints)


if __name__ == "__main__":
    args = inference_args()
    args.predemg = "False"
    main(args)
