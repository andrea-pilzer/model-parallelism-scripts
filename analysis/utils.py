import shutil
from pathlib import Path


def clean_paths(*paths: str) -> None:
    """Remove directories (e.g. checkpoint dirs) before a new training run."""
    for path in paths:
        p = Path(path)
        if p.exists():
            shutil.rmtree(p)
            print(f"Removed: {p}")
