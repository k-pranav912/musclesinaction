"""Run the published inference experiments in the local Conda environment."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SPLITS = Path("musclesinaction/ablation")
PRETRAINED = Path("pretrained-checkpoints")
EXERCISES = tuple(sorted(
    p.stem[3:] for p in (ROOT / SPLITS / "generalization_ID_nocond_exercises").glob("val*.txt")
))
SUBJECTS = tuple(f"Subject{i}" for i in range(10))


def split_paths(distribution, conditioned, people, retrieval, case):
    if distribution == "ood":
        if conditioned and retrieval and not people:
            directory = SPLITS / "generalization_OOD_cond_exercises_nn"
            return directory / f"train{case}.txt", directory / f"val{case}.txt", "ood_exercises"
        directory = SPLITS / ("generalizationpeople" if people else "generalizationexercises")
        return directory / f"train_{case}.txt", directory / f"val_{case}.txt", None
    if conditioned and retrieval:
        directory = SPLITS / "generalization_ID_cond_exercises_nn"
        if people:
            return directory / f"train{case}.txt", directory / f"val{case}.txt", "id_people"
        return directory / "train.txt", directory / f"val{case}.txt", "id_exercises"
    directory = SPLITS / ("generalization_ID_nocond_people" if people else "generalization_ID_nocond_exercises")
    return directory / "train.txt", directory / f"val{case}.txt", None


def checkpoint_path(distribution, conditioned, people, direction, case):
    condition = "cond" if conditioned else "nocond"
    if distribution == "id":
        model = "emgtopose_threed" if direction == "emgtopose" else direction
        epoch = 200 if direction == "emgtopose" and people and not conditioned else 100
        return PRETRAINED / f"generalization_new_{condition}_clean_{model}" / f"model_{epoch}.pth"
    if direction == "posetoemg":
        return PRETRAINED / f"generalization_new_{condition}_{case}_clean" / "model_100.pth"
    directory = PRETRAINED if conditioned and not people else Path("checkpoints")
    epoch = 50 if conditioned and people else 100
    return directory / f"generalization_new_{condition}_{case}_clean_emgtopose" / f"model_{epoch}.pth"


def required_splits(train, val, grouping):
    if grouping == "id_people":
        return [train, *(ROOT / val.parent).glob(f"val*_{val.stem[3:]}.txt")]
    if grouping in ("id_exercises", "ood_exercises"):
        pattern = "_Subject[0-9].txt" if grouping == "id_exercises" else "_Subject[0-9]*.txt"
        vals = sorted((ROOT / val.parent).glob(val.stem + pattern))
        if not vals:
            return [val]
        subjects = [p.stem.rsplit("_", 1)[1] for p in vals]
        prefix = "train" if grouping == "id_exercises" else train.stem + "_"
        return vals + [train.with_name(prefix + subject + ".txt") for subject in subjects]
    return [train, val]


def main(filename):
    experiment = Path(filename).stem
    tags = experiment.split("_")
    direction = tags[-1]
    distribution = tags[1]
    conditioned = "cond" in tags
    people = "people" in tags
    retrieval = "retrieval" in tags
    cases = SUBJECTS if people else EXERCISES

    parser = argparse.ArgumentParser(description=f"Run {experiment.removeprefix('command_')}")
    selection = "--subjects" if people else "--exercises"
    parser.add_argument(selection, dest="cases", nargs="+", choices=cases, default=cases)
    parser.add_argument("--env", default="musclesinaction-gpu")
    parser.add_argument("--percent", type=float, default=1.0, help="Fraction of split to evaluate")
    parser.add_argument("--foreground", action="store_true", help="Run directly without tmux")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without starting jobs")
    if not retrieval:
        parser.add_argument("--resume", type=Path, help="Checkpoint override for a single selected split")
    args = parser.parse_args()
    if not 0 < args.percent <= 1:
        parser.error("--percent must be greater than 0 and at most 1")
    if not retrieval and args.resume and len(set(args.cases)) != 1:
        parser.error(f"--resume requires selecting a single split with {selection}")

    conda = shutil.which("conda")
    if not conda:
        parser.error("conda must be on PATH")

    failed = False
    for case in dict.fromkeys(args.cases):
        train, val, grouping = split_paths(distribution, conditioned, people, retrieval, case)
        if retrieval:
            script = f"retrieval_{grouping or 'id_nocond_exercises'}_{direction}"
            if grouping == "ood_exercises":
                script = f"retrieval_ood_cnn_exercises_{direction}"
            required = required_splits(train, val, grouping)
        else:
            script = f"inference_id_transf_cond_exercises_{direction}"
            checkpoint = args.resume.resolve() if args.resume else checkpoint_path(
                distribution, conditioned, people, direction, case)
            required = [checkpoint, val] if direction == "emgtopose" else [checkpoint, train, val]

        missing = [str(path) for path in required if not (ROOT / path).is_file()]
        if missing:
            print(f"{case}: missing required file(s): {', '.join(missing)}", file=sys.stderr)
            failed = True
            continue
        name = f"{experiment[8:]}_{case}_cuda"
        if args.percent < 1:
            name += f"_fraction_{args.percent:g}".replace(".", "p")
        session = f"mia_{name}"
        log_dir = ROOT / "logs" / name
        command = [
            "env", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
            conda, "run", "--no-capture-output", "-n", args.env, "python", "-u", "-m",
            f"musclesinaction.inference_scripts.{script}",
            "--name", name, "--log_path", str(log_dir),
            "--data_path_train", str(train), "--data_path_val", str(val),
            "--cond", str(conditioned), "--predemg", str(direction == "posetoemg"),
            "--percent", str(args.percent),
        ]
        if not retrieval:
            command.extend(("--resume", str(checkpoint)))
        if args.dry_run:
            print(shlex.join(command))
        elif args.foreground:
            failed |= subprocess.run(command, cwd=ROOT).returncode != 0
        else:
            if subprocess.run(["tmux", "has-session", "-t", f"={session}"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                print(f"Session already exists, skipping: {session}")
                continue
            log_dir.mkdir(parents=True, exist_ok=True)
            console = log_dir / "console.log"
            retain = shlex.join(["tmux", "set-option", "-w", "-t", session, "remain-on-exit", "on"])
            shell_command = f"{retain}; exec {shlex.join(command)} > {shlex.quote(str(console))} 2>&1"
            result = subprocess.run(["tmux", "new-session", "-d", "-s", session,
                                     "-c", str(ROOT), shell_command])
            failed |= result.returncode != 0
            if result.returncode == 0:
                print(f"Started {session}. Log: {console}")
    return int(failed)
