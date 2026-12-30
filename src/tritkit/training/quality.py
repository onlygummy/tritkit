"""Small, deterministic quality policy driven only by fixed validation data."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

from ..config import TrainConfig
from ..data.batching import full_windows
from ..errors import CheckpointError


def evaluation_windows(train: TrainConfig, val_tokens: int, block: int) -> int:
    return min(
        full_windows(val_tokens, block), train.eval_batches * train.effective_batch
    )


def eligibility(train: TrainConfig, val_tokens: int, block: int) -> tuple[bool, str]:
    q = train.quality
    if not q.enabled:
        return False, "disabled_by_config"
    if train.max_steps < q.min_steps:
        return False, "short_training_budget"
    if evaluation_windows(train, val_tokens, block) < q.min_eval_windows:
        return False, "insufficient_fixed_validation_windows"
    return True, "eligible"


def schedule(train: TrainConfig, val_tokens: int, block: int) -> TrainConfig:
    """Offer up to about ten adaptive decision points without unbounded eval work.

    Keep the configured evaluation interval as an upper bound and never exceed
    the requested eval_batches. Aim for ~10% of training windows, subject to
    the minimum sample needed for the validation policy.
    """
    if not eligibility(train, val_tokens, block)[0]:
        return train
    interval = min(train.eval_interval, max(1, train.max_steps // 10))
    evaluations = (train.max_steps + interval - 1) // interval + 1
    minimum = (
        train.quality.min_eval_windows + train.effective_batch - 1
    ) // train.effective_batch
    budget = max(minimum, train.max_steps // (10 * evaluations))
    return replace(
        train, eval_interval=interval, eval_batches=min(train.eval_batches, budget)
    )


@dataclass
class QualityState:
    baseline_val: float | None = None
    best_reference: float | None = None
    stale_evals: int = 0
    reductions: int = 0
    stopped: bool = False
    last_step: int = 0
    observations: int = 0
    decisions: list[dict] = field(default_factory=list)


class QualityController:
    """Reduce LR on a measurable plateau and stop after bounded retries.

    The reference tracks *meaningful* improvements; the separate best-artifact
    tracker still selects every strict validation improvement, even tiny ones.
    State is serialized with optimizer checkpoints so resume cannot reset patience.
    """

    def __init__(self, train: TrainConfig, val_tokens: int, block: int, saved=None):
        self.config = train.quality
        self.max_steps = train.max_steps
        self.windows = evaluation_windows(train, val_tokens, block)
        self.available_windows = full_windows(val_tokens, block)
        self.eval_interval = train.eval_interval
        self.block_size = block
        self.active, self.reason = eligibility(train, val_tokens, block)
        self.state = QualityState()
        if saved is not None:
            try:
                if saved["version"] != 1 or saved["active"] != self.active:
                    raise ValueError("quality policy changed")
                self.state = QualityState(**saved["state"])
                s = self.state
                if (
                    not 0 <= s.reductions <= self.config.max_lr_reductions
                    or s.stale_evals < 0
                    or not 0 <= s.last_step <= self.max_steps
                    or s.observations < 0
                    or type(s.stopped) is not bool
                    or (
                        s.baseline_val is not None and not math.isfinite(s.baseline_val)
                    )
                    or (
                        s.best_reference is not None
                        and not math.isfinite(s.best_reference)
                    )
                    or len(s.decisions) > self.config.max_lr_reductions + 1
                ):
                    raise ValueError("invalid quality state")
            except (TypeError, KeyError, ValueError) as exc:
                raise CheckpointError("Cannot restore adaptive quality state") from exc

    @property
    def multiplier(self) -> float:
        return self.config.lr_factor**self.state.reductions

    @property
    def stopped(self) -> bool:
        return self.state.stopped

    def observe(self, step: int, val_loss: float) -> str | None:
        q, s = self.config, self.state
        if step == 0:
            # Inform the quality report without using the untrained model as a
            # best checkpoint or a plateau reference.
            if s.baseline_val is None and math.isfinite(val_loss):
                s.baseline_val = val_loss
            return None
        if (
            not self.active
            or s.stopped
            or step <= s.last_step
            or not math.isfinite(val_loss)
        ):
            return None
        s.last_step = step
        s.observations += 1
        if s.best_reference is None or val_loss < s.best_reference - q.min_delta:
            s.best_reference = val_loss
            s.stale_evals = 0
            return None
        if step < q.min_steps or step >= self.max_steps:
            return None
        s.stale_evals += 1
        if s.stale_evals < q.patience:
            return None
        s.stale_evals = 0
        if s.reductions < q.max_lr_reductions:
            s.reductions += 1
            event = "reduce_lr"
        elif q.early_stopping:
            s.stopped = True
            event = "early_stop"
        else:
            return None
        s.decisions.append(
            {
                "step": step,
                "action": event,
                "val_loss": val_loss,
                "lr_multiplier": self.multiplier,
            }
        )
        return event

    def snapshot(self) -> dict:
        return {"version": 1, "active": self.active, "state": asdict(self.state)}

    def report(self) -> dict:
        return {
            "active": self.active,
            "reason": self.reason,
            "fixed_validation_windows": self.windows,
            "available_validation_windows": self.available_windows,
            "evaluation_interval": self.eval_interval,
            "required_validation_tokens": self.config.min_eval_windows * self.block_size
            + 1,
            "configuration": asdict(self.config),
            "lr_multiplier": self.multiplier,
            **asdict(self.state),
        }


def finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def perplexity(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        return finite(math.exp(value))
    except OverflowError:
        return None


def quality_report(
    *,
    corpus: dict,
    params: int,
    planned_steps: int,
    completed_steps: int,
    processed_tokens: int,
    max_processed_tokens: int,
    best_step: int,
    selection_val: float,
    exported_val: float,
    final_val: float,
    test_loss: float,
    controller: dict | None,
    stop_reason: str,
    corpus_preparation_target: int | None = None,
    corpus_preparation_mode: str | None = None,
) -> dict:
    """Explain measured quality and limitations without inventing a scalar score."""
    counts = corpus["tokens"]
    data = corpus.get("data_quality", {})
    tokenizer = corpus.get("tokenizer_quality", {})
    holdout = corpus.get("holdout_preparation")
    advices = []
    if holdout and not holdout["target_met"]:
        advices.append(
            "The bounded preparation pass did not reach both held-out targets. Add more distinct documents or increase the corpus target before drawing strong quality conclusions."
        )
    if data.get("quality_rejected", 0):
        advices.append(
            "Conservative corruption/repetition filtering removed flagged documents. Use audit mode to inspect without additional filtering."
        )
    if data.get("duplicates", 0):
        advices.append("Exact normalized duplicates were removed before splitting.")
    unique_ratio = counts["train"] / max(1, params)
    processed_ratio = processed_tokens / max(1, params)
    if unique_ratio < 1:
        advices.append(
            "The prepared training corpus has fewer tokens than parameters. More diverse training data may help more than repeating the same corpus."
        )
        if corpus.get("exhausted"):
            advices.append(
                "This source was exhausted; add more distinct, relevant documents before increasing the training budget."
            )
        else:
            advices.append(
                "The source was not exhausted; use a larger automatic corpus target or increase DatasetConfig.corpus_tokens if the training budget should stay fixed."
            )

    train_density = (
        tokenizer.get("splits", {}).get("train", {}).get("tokens_per_character")
    )
    val_density = tokenizer.get("splits", {}).get("val", {}).get("tokens_per_character")
    if train_density and val_density and val_density > 1.5 * train_density:
        advices.append(
            "Validation text needs substantially more tokens per character than train text. Inspect domain/language mismatch; this is a diagnostic, not proof of tokenizer quality."
        )
    if controller and not controller["active"]:
        advices.append(
            "Adaptive LR/early stopping was disabled because the run or fixed validation sample did not meet its quality policy, or it was explicitly disabled."
        )
    if controller and controller.get("fixed_validation_windows", 0) < 32:
        advices.append(
            "The fixed validation sample is very small; loss differences may not generalize."
        )
    if controller and controller["reason"] == "insufficient_fixed_validation_windows":
        advices.append(
            f"For the configured adaptive policy, at least {controller['required_validation_tokens']:,} validation tokens and a sufficient eval_batches budget are needed."
        )

    val = finite(exported_val)
    test = finite(test_loss)
    baseline = finite((controller or {}).get("baseline_val"))
    if val is not None and baseline is not None and val >= baseline:
        advices.append(
            "The selected checkpoint did not improve validation loss compared with the untrained baseline. Inspect data, budget and learning rate before interpreting generation quality."
        )
    if (
        math.isfinite(final_val)
        and math.isfinite(selection_val)
        and final_val > selection_val + 0.01
    ):
        advices.append(
            "Final validation loss exceeded the selected best checkpoint; the exported artifact retains the earlier best weights."
        )
    return {
        "schema_version": 1,
        "corpus_tokens": counts,
        "corpus_records": corpus["records"],
        "corpus_preparation_target": (
            corpus.get("corpus_target")
            if corpus_preparation_target is None
            else corpus_preparation_target
        ),
        "corpus_preparation_mode": corpus_preparation_mode,
        "cached_corpus_target": corpus.get("corpus_target"),
        "holdout_preparation": holdout,
        "corpus_source_exhausted": corpus.get("exhausted"),
        "data_audit": data,
        "tokenizer": tokenizer,
        "model_parameters": params,
        "corpus_tokens_per_parameter": unique_ratio,
        "processed_tokens_per_parameter": processed_ratio,
        "heuristic_training_tokens_20_per_parameter": params * 20,
        "planned_steps": planned_steps,
        "completed_steps": completed_steps,
        "max_processed_tokens": max_processed_tokens,
        "processed_tokens": processed_tokens,
        "stop_reason": stop_reason,
        "best_step": best_step,
        "initial_validation_loss": baseline,
        "validation_loss_improvement": baseline - val
        if baseline is not None and val is not None
        else None,
        "selection_validation_loss": finite(selection_val),
        "final_training_validation_loss": finite(final_val),
        "exported_validation_loss": val,
        "exported_validation_perplexity": perplexity(val),
        "exported_test_loss": test,
        "exported_test_perplexity": perplexity(test),
        "adaptive_validation": controller,
        "advice": advices,
        "limitations": [
            "The 20 tokens/parameter figure is a rough planning heuristic, not a required budget or quality guarantee.",
            "Loss and perplexity compare fairly only with the same tokenizer and held-out examples.",
            "The source audit is scoped to the scanned prefix; heuristics cannot assess factual or semantic quality.",
            "Test loss is reported only after model selection, never used to adjust training.",
        ],
    }
