"""Default paths for the LCQMC experiment."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "lcqmc"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "lcqmc"


def train_split_path(data_dir):
    """Find a standard training split or the bundled LCQMC sample."""
    data_dir = Path(data_dir)
    train_path = data_dir / "train.jsonl"
    sample_path = data_dir / "train_sample_30k.jsonl"
    if not train_path.is_file() and sample_path.is_file():
        return sample_path
    return train_path
