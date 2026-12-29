"""Continue a run where it stopped.

A checkpoint is the artifact you ship: weights, config, tokenizer. What it
deliberately does not carry is the state that only matters while the run is
still going:

* the optimizer moments, which are the same size as the weights again;
* the step counter, so the learning-rate schedule resumes at the right place;
* the random streams, so the data order and the dropout masks continue.

Keeping them in a separate file leaves the checkpoint format and its size
alone. A rerun with an equal configuration, corpus and fingerprint resumes
automatically; a mismatch starts fresh instead of refusing the pair.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import metadata as schema
from .optimize import restore_scaler_state, scaler_state

# The AdamW state per parameter. `step` is the bias-correction counter.
SLOTS = ("step", "exp_avg", "exp_avg_sq")
# Only the moments are rounded to fp32 on the way out; the counter keeps its
# own dtype so the optimizer recognises it.
MOMENTS = ("exp_avg", "exp_avg_sq")


@dataclass(frozen=True)
class Info:
    """Header facts read without loading any optimizer state."""

    step: int
    fingerprint: str


class State:
    """What a resumed run needs: where it was and what it had drawn."""

    def __init__(
        self,
        step: int,
        train_rng: dict,
        eval_rng: dict,
        quality_state: dict | None = None,
    ) -> None:
        self.step = step
        self.train_rng = train_rng
        self.eval_rng = eval_rng
        self.quality_state = quality_state


def save(
    path: Path,
    model,
    optimizer,
    *,
    step: int,
    train_rng: np.random.Generator,
    eval_rng: np.random.Generator,
    fingerprint: str,
    quality_state: dict | None = None,
) -> None:
    """Write the resumable state beside the checkpoint, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {
        schema.TORCH_RNG: torch.get_rng_state(),
    }
    device = next(model.parameters()).device
    if device.type == "cuda":
        tensors["rng.cuda"] = torch.cuda.get_rng_state(device)
    scalars: dict[str, object] = {}
    for name, parameter in model.named_parameters():
        tensors[f"master.{name}"] = parameter.detach().cpu().contiguous()
        state = optimizer.state.get(parameter)
        if not state:
            continue
        for slot in SLOTS:
            value = state.get(slot)
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                tensor = value.detach().to("cpu")
                if slot in MOMENTS:
                    tensor = tensor.to(torch.float32)
                tensors[f"{slot}.{name}"] = tensor.contiguous()
            else:
                scalars[f"{slot}.{name}"] = value

    metadata = {
        schema.FORMAT_VERSION: schema.CURRENT_FORMAT,
        schema.STEP: str(step),
        schema.RNG_TRAIN: json.dumps(train_rng.bit_generator.state),
        schema.RNG_EVAL: json.dumps(eval_rng.bit_generator.state),
        schema.FINGERPRINT: fingerprint,
    }
    if quality_state is not None:
        metadata[schema.QUALITY_STATE] = json.dumps(quality_state, allow_nan=False)
    if scalars:
        metadata[schema.OPTIMIZER_SCALARS] = json.dumps(scalars)
    scale = scaler_state(optimizer)
    if scale is not None:
        metadata[schema.GRAD_SCALER] = json.dumps(scale)

    tmp = path.with_name(path.name + ".tmp")
    try:
        save_file(tensors, str(tmp), metadata=metadata)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def info(path: Path) -> Info | None:
    """Step and fingerprint from the header, or None when unreadable."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with safe_open(str(path), framework="pt") as handle:
            metadata = handle.metadata() or {}
            schema.check_version(metadata)
            if schema.STEP not in metadata:
                return None
            return Info(
                step=int(metadata[schema.STEP]),
                fingerprint=str(metadata.get(schema.FINGERPRINT, "")),
            )
    except Exception:
        return None


def load(
    path: Path,
    model,
    optimizer,
    *,
    expect_step: int | None = None,
    expect_fingerprint: str | None = None,
) -> State | None:
    """Restore optimizer moments and random streams. None when not usable.

    Everything is parsed before anything is applied, so a file that opens and
    then fails leaves the optimizer untouched and "start fresh" really is
    fresh. The caller decides how to handle an unusable file.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        with safe_open(str(path), framework="pt") as handle:
            metadata = handle.metadata() or {}
            schema.check_version(metadata)
            if schema.STEP not in metadata:
                return None
            step = int(metadata[schema.STEP])
            if expect_step is not None and step != expect_step:
                return None
            fingerprint = str(metadata.get(schema.FINGERPRINT, ""))
            if expect_fingerprint is not None and fingerprint != expect_fingerprint:
                return None

            train_rng = json.loads(metadata[schema.RNG_TRAIN])
            eval_rng = json.loads(metadata[schema.RNG_EVAL])
            scalars = json.loads(metadata.get(schema.OPTIMIZER_SCALARS, "{}"))
            scale = json.loads(metadata.get(schema.GRAD_SCALER, "null"))
            quality_state = json.loads(metadata.get(schema.QUALITY_STATE, "null"))
            if quality_state is not None and not isinstance(quality_state, dict):
                return None
            if scale is not None and not isinstance(scale, dict):
                return None
            torch_state = handle.get_tensor(schema.TORCH_RNG)

            keys = set(handle.keys())
            device = next(model.parameters()).device
            if (device.type == "cuda") != ("rng.cuda" in keys):
                return None
            cuda_state = handle.get_tensor("rng.cuda") if "rng.cuda" in keys else None
            masters = []
            saved = []
            for name, parameter in model.named_parameters():
                weight = handle.get_tensor(f"master.{name}")
                if weight.shape != parameter.shape or weight.dtype != parameter.dtype:
                    return None
                masters.append((parameter, weight.to(parameter.device)))
                for slot in SLOTS:
                    key = f"{slot}.{name}"
                    if key in keys:
                        saved.append(
                            (
                                parameter,
                                slot,
                                handle.get_tensor(key)
                                .clone()
                                .to("cpu" if slot == "step" else parameter.device),
                            )
                        )

            # Past this point nothing can fail quietly: every field parsed.
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device)
            with torch.no_grad():
                for parameter, weight in masters:
                    parameter.copy_(weight)
            for parameter, slot, value in saved:
                optimizer.state.setdefault(parameter, {})[slot] = value
            by_name = dict(model.named_parameters())
            for key, value in scalars.items():
                slot, _, name = key.partition(".")
                if name in by_name:
                    optimizer.state.setdefault(by_name[name], {})[slot] = value

            restore_scaler_state(optimizer, scale)
            return State(
                step=step,
                train_rng=train_rng,
                eval_rng=eval_rng,
                quality_state=quality_state,
            )
    except Exception:
        return None


def restore_streams(
    state: State, train_rng: np.random.Generator, eval_rng: np.random.Generator
) -> None:
    """Put both generators back where the saved run left them."""
    train_rng.bit_generator.state = state.train_rng
    eval_rng.bit_generator.state = state.eval_rng


def discard(path: Path) -> None:
    """Delete the resume state. A finished run keeps nothing to resume."""
    Path(path).unlink(missing_ok=True)
