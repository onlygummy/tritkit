"""Find local document files."""

from pathlib import Path

from ..errors import DataError

SUFFIXES = (".jsonl", ".parquet", ".txt")


def find_files(source: Path) -> list[Path]:
    """The input files under `source`: a file itself or a directory."""
    source = Path(source)
    if not source.exists():
        raise DataError(
            f"no input data at {source}; pass a .txt, .jsonl or .parquet file or a directory"
        )
    if source.is_file():
        if source.suffix.lower() not in SUFFIXES:
            raise DataError(
                f"{source} is not a supported input; use .txt, .jsonl or .parquet"
            )
        return [source]

    files = sorted(
        path
        for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in SUFFIXES
    )
    if not files:
        raise DataError(
            f"no .txt, .jsonl or .parquet files in {source}; "
            "put corpus files there or pass one file"
        )
    return files
