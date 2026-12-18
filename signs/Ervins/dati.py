import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import load_data as g

# Kopīgo ielādētāju nemainām. Lokālo kopiju glabājam projekta mapē.
if not (g.TRAIN_CSV.exists() and g.TEST_CSV.exists()):
    g.DATA_DIR = ROOT / "data/gtsrb"
    g.TRAIN_CSV = g.DATA_DIR / "Train.csv"
    g.TEST_CSV = g.DATA_DIR / "Test.csv"

if __name__ == "__main__":
    g.download()
