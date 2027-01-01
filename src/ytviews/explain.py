"""Per-prediction explanations: exact Shapley values over feature groups.

The question answered is *"why does the model expect this many views rather than what an average
video of the same age gets?"*. Each feature group (title text, thumbnail, channel size, ...) is
either "as given" or replaced by its training average; with ~10 groups every one of the 2^10
combinations fits in a single forward pass, so the Shapley values are exact rather than sampled.

Effects are additive in log1p space, i.e. multiplicative on views + 1:
``(baseline_views + 1) x factor_1 x factor_2 x ... = predicted_views + 1``. For views in the
hundreds or more that is the views' own product; for small counts (likes, comments) the
factors are ratios of count + 1.

With ``reference=`` another video takes the average video's place, which answers *"why does
this version beat that one?"*: ``ytviews plan`` uses it to split the uplift of the best version
over the draft between title, thumbnail and publish time, interactions included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .evaluate import input_groups

if TYPE_CHECKING:  # pragma: no cover
    from .predictor import Predictor, VideoInput

# Age is held at the requested value: "views after 7 days" should be explained relative to an
# average video *after 7 days*, not relative to an average-aged video.
FIXED_GROUPS = ("video age",)


# Groups explained against the video's own value when it gave none of their inputs: compared
# with the average, an input nobody gave (imputed, flagged missing) would get an effect.
OCR_TITLE_GROUP = "thumbnail text vs title"  # the OCR title-overlap column: it reads the title


def not_given(video: VideoInput) -> set[str]:
    """The feature groups none of whose inputs ``video`` gives."""
    out = set()
    if (
        video.subscribers is None
        and video.channel_video_count is None
        and (video.channel_total_views is None)
    ):
        out.add("channel size")
    if not video.recent_video_views and video.days_since_last_upload is None:
        out.add("channel history")
    if video.duration_s is None and video.is_short is None:
        out.add("format")
    if not video.language:
        out.add("language")
    if not (video.description or "").strip():
        out.add("description text")
        if not video.tags:
            out.add("description stats")
    return out


@dataclass
class Explanation:
    baseline_views: float
    predicted_views: float
    effects: pd.DataFrame  # columns: group, log_effect, factor, given

    def summary(self, top: int | None = None) -> list[str]:
        rows = self.effects if top is None else self.effects.head(top)
        return [f"{r.group:<18} " + (f"x{r.factor:.2f}" if getattr(r, "given", True)
                                     else "not given") for r in rows.itertuples()]  # fmt: skip


def _baseline_inputs(predictor: Predictor, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The 'average inputs' video: standardised features at 0 (= training mean), commonest
    category. It is the prediction for a video whose every input is average, not the average
    prediction over real videos (a nonlinear model gives those different numbers).

    The thumbnail's last column is a missing flag, not standardised: 0 there means "has a
    thumbnail", so it keeps the video's own value. Otherwise a video explained without one
    would get a thumbnail effect for a thumbnail nobody gave.
    """
    base = {k: np.zeros_like(v) for k, v in x.items()}
    if "thumbnail" in x:
        base["thumbnail"][:, -1] = x["thumbnail"][:, -1]
    known = predictor.features.categories_
    counts = {
        c: n for c, n in getattr(predictor.features, "category_counts_", {}).items() if c in known
    }
    if counts:
        base["category"][:] = known[max(counts, key=counts.get)]
    return base


def shapley_values(value: np.ndarray, n: int) -> np.ndarray:
    """Exact Shapley values from ``value[m]``, the outcome of coalition bitmask ``m`` (2^n rows).

    Each player's value is the weighted sum of its marginal contributions over every coalition
    that contains it, ``|S|! (n-|S|-1)! / n!`` for the coalition S it joins; vectorised over
    coalitions, since row ``m`` and row ``m - 2^i`` differ only in player ``i``.
    """
    rows = np.arange(2**n)
    size = np.array([bin(m).count("1") for m in rows])  # coalition size, player included
    weight = np.array([math.factorial(k - 1) * math.factorial(n - k) / math.factorial(n)
                       if k else 0.0 for k in range(n + 1)])[size]  # fmt: skip
    phi = np.zeros(n)
    for i in range(n):
        joined = rows[(rows >> i) & 1 == 1]
        phi[i] = np.sum(weight[joined] * (value[joined] - value[joined - (1 << i)]))
    return phi


def explain(
    predictor: Predictor, video: VideoInput, reference: VideoInput | None = None
) -> Explanation:
    x = predictor.features.transform(pd.DataFrame([video.to_row()]))
    groups = {n: g for n, g in input_groups(x).items() if n not in FIXED_GROUPS}
    encoder = getattr(predictor.features, "image_encoder_", None) or getattr(
        predictor.features, "image_encoder", None
    )
    if "thumbnail" in x and getattr(encoder, "reads_text", False):
        # the OCR columns end with the thumbnail-title word overlap, before the missing flag:
        # it changes with the title, so it is the title's doing, not the thumbnail's
        width = x["thumbnail"].shape[1]
        overlap = width - 2
        groups["thumbnail"] = ("thumbnail", [c for c in range(width) if c != overlap])
        groups[OCR_TITLE_GROUP] = ("thumbnail", [overlap])
    missing = set()
    if reference is None:
        base = _baseline_inputs(predictor, x)
        missing = not_given(video) & set(groups)
        for name in missing:  # against its own (imputed) value: no effect, shown as not given
            key, cols = groups[name]
            if cols is None:
                base[key] = x[key].copy()
            else:
                base[key][:, cols] = x[key][:, cols]
    else:
        base = predictor.features.transform(pd.DataFrame([reference.to_row()]))
    for name in FIXED_GROUPS:  # fixed groups always take the actual value
        key, cols = input_groups(x)[name]
        base[key][:, cols] = x[key][:, cols]
    names = list(groups)
    n = len(names)

    # Build one row per coalition (bitmask over groups): actual values where the bit is set.
    masks = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(bool)
    batch = {k: np.repeat(v, len(masks), axis=0) for k, v in base.items()}
    for i, name in enumerate(names):
        key, cols = groups[name]
        on = masks[:, i]
        if cols is None:
            batch[key][on] = x[key][0]
        else:
            rows = np.flatnonzero(on)
            batch[key][np.ix_(rows, cols)] = x[key][0, cols]
    value = predictor.regressor.predict(batch)  # median log1p(views) per coalition

    phi = shapley_values(value, n)

    effects = pd.DataFrame({"group": names, "log_effect": phi, "factor": np.exp(phi),
                            "given": [name not in missing for name in names]})  # fmt: skip
    effects = effects.reindex(effects["log_effect"].abs().sort_values(ascending=False).index)
    return Explanation(
        baseline_views=max(float(np.expm1(value[0])), 0.0),
        predicted_views=max(float(np.expm1(value[-1])), 0.0),
        effects=effects.reset_index(drop=True),
    )
