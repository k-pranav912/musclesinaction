"""Launch this experiment using the shared inference launcher."""
from pathlib import Path
import sys

if __package__:
    from ..launcher import main
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from launcher import main


if __name__ == "__main__":
    raise SystemExit(main(__file__))
