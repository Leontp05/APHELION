"""Makes the `aphelion` package importable when pytest is started from the repo root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
