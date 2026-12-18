"""Fetch the tested VIBE stack into an isolated local source directory."""
from pathlib import Path
import subprocess

VENDOR = Path(__file__).resolve().parent / ".vendor"
SOURCES = {
    "VIBE": ("VIBE", "851f779407445b75cd1926402f61c931568c6947"),
    "tracker": ("multi-person-tracker", "2803ac529dc77328f0f1ff6cd9d36041e57e7288"),
    "yolo": ("yolov3-pytorch", "d7192c9f6cec43f7db4bd91186b2c0401eafd5a6"),
}


def replace_source(path, old, new):
    source = path.read_text()
    if new in source:
        return
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected upstream source in {path}")
    path.write_text(source.replace(old, new, 1))


def setup():
    VENDOR.mkdir(exist_ok=True)
    for directory, (repository, revision) in SOURCES.items():
        checkout = VENDOR / directory
        if not checkout.exists():
            subprocess.run(["git", "clone", "--quiet",
                            f"https://github.com/mkocabas/{repository}.git", str(checkout)], check=True)
            subprocess.run(["git", "checkout", "--quiet", "--detach", revision], cwd=checkout, check=True)
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        if actual != revision:
            raise RuntimeError(f"{checkout} is at {actual}. Expected {revision}.")

    # SPIN already initializes the backbone from the local checkpoint.
    replace_source(VENDOR / "VIBE/lib/models/vibe.py",
                   "self.hmr = hmr()", "self.hmr = hmr(pretrained=False)")
    # Each run uses a private working directory for its decoded images.
    replace_source(VENDOR / "VIBE/demo.py",
                   "video_to_images(video_file, return_info=True)",
                   'video_to_images(video_file, img_folder="frames", return_info=True)')
    # Use the repository assets and bundled detector config without a home-directory cache.
    path = VENDOR / "yolo/yolov3/yolo.py"
    source = path.read_text()
    if "MIA_VIBE_YOLO_WEIGHTS" not in source:
        start = source.index('        homedir = os.path.expanduser("~")')
        end = source.index("        self.conf_thres", start)
        replace_source(path, source[start:end],
                       '        weights_path = os.environ["MIA_VIBE_YOLO_WEIGHTS"]\n'
                       '        model_def = os.path.join(os.path.dirname(__file__), "config", "yolov3.cfg")\n\n')
    print(f"VIBE sources ready under {VENDOR}")


if __name__ == "__main__":
    setup()
