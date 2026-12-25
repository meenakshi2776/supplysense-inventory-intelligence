"""Allow `python scripts/<name>.py` from any folder without installing the project."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
