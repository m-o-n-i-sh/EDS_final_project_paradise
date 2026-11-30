"""Restore files deduplicated in DATASET_EDS_CLEAN.zip after extraction."""
import filecmp
import json
import shutil
from pathlib import Path


def restore(root):
    data = (root / "data").resolve()
    mapping = json.loads((data / "archive_aliases.json").read_text())
    for target, source in mapping.items():
        src, dst = (root / source).resolve(), (root / target).resolve()
        if not (src.is_relative_to(data) and dst.is_relative_to(data)):
            raise ValueError("Archive entry outside data directory")
        if dst.exists():
            if not filecmp.cmp(src, dst, shallow=False):
                raise FileExistsError(dst)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    print(f"Restored or verified {len(mapping)} logical dataset paths.")


if __name__ == "__main__":
    restore(Path(__file__).resolve().parents[1])
