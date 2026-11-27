# Local Environment Setup

Use `musclesinaction-gpu` for training and CUDA inference.
`environment-gpu.yml` includes the original package set with versions compatible
with Python 3.10 and CUDA-enabled PyTorch.

## Create the environment

```bash
conda env create --file environment-gpu.yml
conda activate musclesinaction-gpu
```

If an environment with this name already exists, update it instead:

```bash
conda env update --name musclesinaction-gpu --file environment-gpu.yml
conda activate musclesinaction-gpu
```

The environment pins PyTorch 2.7.1 and torchvision 0.22.1 with CUDA 12.8,
TensorFlow 2.15.1, and NumPy 1.23.5. NumPy stays below 1.24 for the aliases
used by `chumpy`. Pip 24.3.1 retains its legacy build support.

## Verify the installation

From the repository root:

```bash
python -m pip check
python -c "import torch, torchvision, tensorflow, numpy, scipy, cv2, pandas, sklearn, smplx, pyrender, trimesh, yaml, wandb; print('core imports OK')"
```

The code can also be syntax-checked with:

```bash
python -m compileall -q musclesinaction
```

## Inference

Download and place the dataset as described in the project README. From the
repository root, run the pose-to-EMG example on CUDA:

```bash
python musclesinaction/inference_commands/posetoemg/command_id_cond_exercises_transf_posetoemg.py --exercises Running
```

Omit `--exercises Running` to launch all 15 exercise splits. Each job uses
`conda run -n musclesinaction-gpu` and a session named
`mia_posetoemg_gpu_<exercise>`. Logs are stored under
`logs/generalization_new_cond_<exercise>_clean_baseline_perex_gpu/`.
Completed panes remain available, and existing sessions are skipped.
To rerun a completed job without deleting its session, use, for example,
`tmux respawn-pane -t mia_posetoemg_gpu_Running`.

The other example launchers also use `musclesinaction-gpu`. Transformer
inference and nearest-neighbor retrieval both run on CUDA:

```bash
python musclesinaction/inference_commands/emgtopose/command_id_cond_exercises_transf_emgtopose.py --exercises Running
python musclesinaction/inference_commands/posetoemg/command_id_cond_people_transf_posetoemg.py --subjects Subject5
python musclesinaction/inference_commands/emgtopose/command_ood_cond_exercise_retrieval_emgtopose.py --exercises Running
```

Use `--foreground` to run without tmux or `--dry-run` to check required files
and preview the command. The published conditioned model weights support
in-distribution evaluation by exercise and by subject. EMG-to-pose by subject
uses the published epoch-100 checkpoint in place of the unavailable epoch-200
file referenced by the original launcher. Other Transformer experiments
require weights matching the conditioning and split. The launcher lists any
missing checkpoint paths. To use a matching checkpoint stored elsewhere,
select one exercise or subject and pass `--resume /path/to/model.pth`.

## Training

Update the dataset and output paths in
`musclesinaction/configs/train.yaml`, then run:

```bash
python musclesinaction/train.py
```

The training configuration controls whether the model predicts EMG or pose,
the data split, checkpoint directory, device, and other training options.

## Archived environment

`environment.yml` records the original `musclesinaction` environment with
Python 3.8, PyTorch 1.4, and TensorFlow 2.2. `requirements.txt` is the
historical dependency export. Both files are kept for archival reference.
