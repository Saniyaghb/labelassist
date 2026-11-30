import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))  # makes `import app...` work in the eval scripts
RESULTS = ROOT / "eval" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
