"""Training loop for :class:`~ytviews.model.ViewsNet`: ensembles, early stopping, calibration."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

from .blend import BlendedRegressor  # noqa: F401  (moved; imported from here before)
from .features import NUMERIC_FEATURES
from .intervals import check_quantiles, widen
from .model import ViewsNet, pinball_loss

# a target whose std is below this share of its mean (or of 1) is constant, not scaled by it
MIN_TARGET_STD = 1e-4


@dataclass
class TrainConfig:
    epochs: int = 300
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-2
    patience: int = 25
    val_fraction: float = 0.15
    hidden: int = 64
    dropout: float = 0.2
    embed_dropout: float = 0.5
    ensemble: int = 5
    augmented_weight: float = 0.3  # loss weight of augmented (context-dropped) copies
    seed: int = 42
    numeric_embedding: str = "linear"  # "linear" | "periodic" (per-feature PLR embeddings)
    growth_head: bool = True  # age enters only through a monotone growth curve
    launch_curve: bool = True  # add a launch term to the growth curve (needs age_stats)
    quantiles: tuple[float, ...] = field(default=(0.1, 0.5, 0.9))

    def __post_init__(self) -> None:
        self.quantiles = check_quantiles(self.quantiles)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["quantiles"] = list(self.quantiles)
        return d


def _to_tensors(inputs: dict[str, np.ndarray], idx: np.ndarray | None = None):
    out = {}
    for k, v in inputs.items():
        arr = v if idx is None else v[idx]
        out[k] = torch.tensor(arr, dtype=torch.long if k == "category" else torch.float32)
    return out


class NeuralRegressor:
    """An ensemble of :class:`ViewsNet` models predicting quantiles of log1p(views)."""

    def __init__(
        self,
        config: TrainConfig,
        n_numeric: int,
        embed_dims: dict[str, int],
        n_categories: int,
        age_stats: tuple[float, float] | None = None,
    ) -> None:
        self.config = config
        # (mean, std) of the log1p(age) column, for the growth curve's launch term
        self.age_stats = age_stats
        self.model_kwargs = {
            "n_numeric": n_numeric,
            "embed_dims": dict(embed_dims),
            "n_categories": n_categories,
            "hidden": config.hidden,
            "dropout": config.dropout,
            "embed_dropout": config.embed_dropout,
            "quantiles": tuple(config.quantiles),
            "numeric_embedding": config.numeric_embedding,
            "age_index": NUMERIC_FEATURES.index("log_age_days") if config.growth_head else None,
        }
        self.members: list[ViewsNet] = []
        self.y_mean = 0.0
        self.y_std = 1.0
        self.interval_offset = 0.0  # conformal widening of the outer quantiles (log space)
        self.history: list[dict[str, Any]] = []

    @property
    def quantiles(self) -> tuple[float, ...]:
        return tuple(sorted(self.config.quantiles))

    # ------------------------------------------------------------------ training
    def fit(
        self,
        inputs: dict[str, np.ndarray],
        y: np.ndarray,
        groups: np.ndarray | None = None,
        log: Callable[[str], None] | None = None,
        augmented: np.ndarray | None = None,
    ) -> NeuralRegressor:
        """Fit the ensemble.

        ``augmented`` marks synthetic training copies (see ``features.drop_channel_context``):
        they are down-weighted in the loss and never used for early stopping or calibration,
        so both are judged on real inputs only.
        """
        cfg = self.config
        y = np.asarray(y, dtype=np.float32)
        real = np.ones(len(y), bool) if augmented is None else ~np.asarray(augmented, bool)
        if augmented is not None and groups is None:
            # each row its own group: a copy could train while its original validates, so
            # early stopping and the intervals would be judged on inputs already seen
            raise ValueError("fit(augmented=...) needs groups that tie each copy to its original")
        if not real.any():
            raise ValueError("no real (non-augmented) rows to fit on")
        self.y_mean, self.y_std = float(y[real].mean()), float(y[real].std())
        # a constant target's float32 std is rounding noise (about 1e-6), not a scale: the
        # standardised target would be noise at +-1 and the launch term scaled by ~1e6
        if not self.y_std > MIN_TARGET_STD * max(1.0, abs(self.y_mean)):
            self.y_std = 1.0
        y_std = (y - self.y_mean) / self.y_std
        if cfg.launch_curve and cfg.growth_head and self.age_stats is not None:
            self.model_kwargs["launch"] = {
                "age_mean": float(self.age_stats[0]),
                "age_std": float(self.age_stats[1]),
                "y_std": self.y_std,
            }
        groups = np.arange(len(y)) if groups is None else np.asarray(groups)
        if len(np.unique(groups[real])) < 2:
            raise ValueError(
                "training needs at least 2 videos (or channels, with a channel split): one "
                "to learn from and one to stop and calibrate on"
            )
        weight = np.where(real, 1.0, cfg.augmented_weight).astype(np.float32)

        self.members, self.history = [], []
        conformity: list[np.ndarray] = []
        for k in range(cfg.ensemble):
            seed = cfg.seed + k
            splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.val_fraction, random_state=seed)
            tr, va = next(splitter.split(y, groups=groups))
            va = va[real[va]]
            if len(tr) < 2:  # every batch needs 2 rows: the member would never be trained
                raise ValueError(f"member {k + 1}'s training split has {len(tr)} row(s); "
                                 "training needs more videos")  # fmt: skip
            if not len(va):  # every held-out row a copy: nothing real to stop or calibrate on
                raise ValueError("the validation split holds no real rows; pass groups that "
                                 "tie each augmented copy to its original")  # fmt: skip
            member, info = self._fit_member(inputs, y_std, weight, tr, va, seed)
            self.members.append(member)
            self.history.append(info)
            if log:
                log(
                    f"  member {k + 1}/{cfg.ensemble}: best epoch {info['best_epoch']}, "
                    f"val MAE {info['val_mae']:.3f} (log views)"
                )
            # Scored per member on its own validation rows, which also chose its best epoch
            # (errors a little small) and which it predicts alone, not averaged with the rest
            # (errors a little large). A calibration set held out from every member and scored
            # on the average was measured instead (10% of videos, README data, two seeds): the
            # members, trained on less, got worse (network MAE 0.505/0.511 -> 0.520/0.517) and
            # coverage no steadier (86/87% -> 83/87%; the blend 88/88% -> 84/89%). Kept as is.
            q = self._predict_member(member, _to_tensors(inputs, va))
            conformity.append(np.maximum(q[:, 0] - y[va], y[va] - q[:, -1]))

        scores = np.concatenate(conformity)
        n = len(scores)
        coverage = self.quantiles[-1] - self.quantiles[0]
        level = min(1.0, math.ceil((n + 1) * coverage) / n)
        self.interval_offset = float(np.quantile(scores, level))
        return self

    def _fit_member(self, inputs, y_std, weight, tr, va, seed):
        cfg = self.config
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ViewsNet(**self.model_kwargs)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
        x_va, y_va = _to_tensors(inputs, va), torch.as_tensor(y_std[va])
        best = (float("inf"), 0, None)
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            order = rng.permutation(tr)
            for start in range(0, len(order), cfg.batch_size):
                idx = order[start : start + cfg.batch_size]
                if len(idx) < 2 or not weight[idx].any():  # one row, or all weighted 0 (0/0)
                    continue
                pred = model(_to_tensors(inputs, idx))
                loss = pinball_loss(
                    pred,
                    torch.as_tensor(y_std[idx]),
                    model.quantiles,
                    torch.as_tensor(weight[idx]),
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                val_loss = float(pinball_loss(model(x_va), y_va, model.quantiles))
            sched.step(val_loss)
            if val_loss < best[0] - 1e-5:
                best = (val_loss, epoch, copy.deepcopy(model.state_dict()))
            elif epoch - best[1] >= cfg.patience:
                break
        if best[2] is None:  # every validation loss was NaN: NaN inputs, or training diverged
            raise ValueError(
                "training never reached a finite validation loss (check the data for NaN or "
                "infinite values, or lower the learning rate)"
            )
        model.load_state_dict(best[2])
        model.eval()
        with torch.no_grad():
            med = model(x_va)[:, model.median_index].numpy()
        val_mae = float(np.abs(med - y_std[va]).mean() * self.y_std)
        return model, {"best_epoch": best[1], "val_loss": best[0], "val_mae": val_mae}

    # ------------------------------------------------------------------ inference
    def _predict_member(self, model: ViewsNet, x: dict[str, torch.Tensor]) -> np.ndarray:
        with torch.no_grad():
            return model(x).numpy() * self.y_std + self.y_mean

    def predict_quantiles(self, inputs: dict[str, np.ndarray], calibrated: bool = True):
        """Return an ``(n, n_quantiles)`` array of log1p(views) quantiles."""
        x = _to_tensors(inputs)
        q = np.mean([self._predict_member(m, x) for m in self.members], axis=0)
        if calibrated:
            widen(q, self.quantiles.index(0.5), self.interval_offset)
        return q

    def predict(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return self.predict_quantiles(inputs)[:, self.quantiles.index(0.5)]

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "model_kwargs": self.model_kwargs,
            "members": [m.state_dict() for m in self.members],
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "interval_offset": self.interval_offset,
            "history": self.history,
            "age_stats": None if self.age_stats is None else list(self.age_stats),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> NeuralRegressor:
        cfg = dict(state["config"])
        cfg["quantiles"] = tuple(cfg["quantiles"])
        kw = copy.deepcopy(state["model_kwargs"])  # a refit writes to it, not the caller's
        # Models saved before these options existed used the original architecture.
        cfg.setdefault("numeric_embedding", kw.get("numeric_embedding", "linear"))
        cfg.setdefault("growth_head", kw.get("age_index") is not None)
        age = state.get("age_stats")  # a refit rebuilds the launch term from it
        obj = cls(TrainConfig(**cfg), kw["n_numeric"], kw["embed_dims"], kw["n_categories"],
                  None if age is None else tuple(age))  # fmt: skip
        obj.model_kwargs = kw
        for sd in state["members"]:
            m = ViewsNet(**kw)
            m.load_state_dict(sd)
            m.eval()
            obj.members.append(m)
        obj.y_mean, obj.y_std = state["y_mean"], state["y_std"]
        obj.interval_offset = state["interval_offset"]
        obj.history = state.get("history", [])
        return obj
