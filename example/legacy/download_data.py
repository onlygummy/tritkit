"""Download the Alpaca Parquet file used by `example/legacy/train.py`.

The dataset is CC BY-NC 4.0 and intended for research/non-commercial use:
https://huggingface.co/datasets/tatsu-lab/alpaca

The file is written to `data/`, which is ignored by git, so the corpus is
never committed with the code.
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
URL = (
    "https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/"
    "train-00000-of-00001-a09b74b3ef9c3b56.parquet"
)
DEST = DATA_DIR / "train-00000-of-00001-a09b74b3ef9c3b56.parquet"


def download(destination: Path = DEST, url: str = URL) -> Path:
    """Fetch `url` to `destination` unless the file is already there."""
    destination = Path(destination)
    if destination.exists():
        print(f"already present: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "tritkit-example"}
    )
    print(f"downloading {url}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response, \
                tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        tmp.replace(destination)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    megabytes = destination.stat().st_size / 1e6
    print(f"saved {destination} ({megabytes:.1f} MB)")
    return destination


def main() -> int:
    print(
        "Stanford Alpaca is CC BY-NC 4.0 and intended for research use only."
    )
    try:
        download()
    except Exception as error:
        print(
            f"download failed: {error}\n"
            f"Fetch it in a browser from:\n  {URL}\n"
            f"and save it as:\n  {DEST}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
