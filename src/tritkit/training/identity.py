"""Resume fingerprint: the identity a saved run must match to continue.

Kept separate from `resume.py` so `run.py` can compute a fingerprint before
torch is imported. Display-only settings such as `progress` are excluded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

from ..config import Config
from ..data.tokenizer import Tokenizer


def fingerprint(mode: str, cfg: Config, corpus_sha: str,
                tokenizer: Tokenizer) -> str:
    """Identity of everything that must match for a resume to be valid."""
    train = asdict(cfg.train)
    train.pop("progress", None)
    payload = {
        "mode": mode,
        "model": asdict(cfg.model),
        "train": train,
        "corpus": corpus_sha,
        "tokenizer": tokenizer.to_dict(),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
