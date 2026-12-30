import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from glad.training.study import read_config, run
from glad.training.student import VARIANTS


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/student.yaml")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    run(read_config(args.config), args.variant)
