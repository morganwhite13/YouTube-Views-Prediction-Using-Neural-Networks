"""How a saved model holds up on videos published after it was trained.

This is the only fully out-of-sample check there is: neither the model nor any choice made while
building it (split, tuning, blend weight) could have seen these videos. Keep collecting
(``ytviews refresh`` or the scheduled workflow) and run ``ytviews monitor`` now and then; when
the live error drifts well above the error measured at training time, retrain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .evaluate import OURS_NAME, regression_metrics
from .features import add_channel_history, log_views
from .predictor import Predictor

DEGRADED_RATIO = 1.25  # live MAE this much above the training-time test MAE -> retrain
# Measured on the README data (a healthy model's held-out videos as the "new" ones): at the
# 30-video minimum it raises a false alarm 5% of the time, whether new videos come one by one
# or channel by channel (4.7% / 5.0%), under 1% from 60 videos. No other test is needed.
# That treats the training-time error as exact: it needs as many held-out videos, too.
# Measured again (round 137, 267 held-out videos from 74 channels, drawn as "new" ones):
# - age: the youngest videos have the smallest errors (under 7 days 0.82-0.87x the reference,
#   the 30 youngest 0.87x), so a refresh right after uploads doesn't raise false alarms;
# - repeated looks: checking after every new video from 30 to 100 alarms 7.9% of the time
#   (every 10 videos to 200: 5.3%) against 4.1% for one check;
# - few channels: 30 new videos from 1-5 channels alarm 13-17% of the time (10 channels:
#   8%). Also requiring a channel-resampled lower bound above the reference cut that to
#   0-8.5%, but caught a real 1.5x degradation less often (spread: 90% -> 82%; 5 channels:
#   77% -> 57%; one channel: never). A false alarm costs one retrain that the keep-better
#   gate then judges; a missed one keeps a worse model: the rule stays as it is.
# Measured again (round 153, the README store replayed: a model trained on it as of 16 Dec,
# scored on later uploads): the *saved* model is the refit on all data, and its live error
# was 0.72-0.78x the reference (0.534 on 57 videos by 23 Dec, 0.490 on 107 by 30 Dec,
# against 0.680 from the train-split model's 260 test videos). So a real degradation must
# reach about 1.6-1.7x before it shows as 1.25x. One replay, one seed: not yet a basis for
# another threshold. The reference is also only channels the split trained on in effect:
# on the README data every test video's channel was in the training rows (267 of 267).
# Round 154 replayed it at five dates (5-19 Dec), two seeds each: the live error stayed
# 0.49-0.53, but the reference moved with the store (0.49-0.68), so the ratio ran
# 0.72-1.05; false alarms 0-5%, a real 1.5x degradation caught 9-98% of the time. The
# reference mixes test videos at their last snapshot, some refreshed and some weeks stale
# (those score worse: 0.83 vs 0.62 on 16 Dec), and even the freshest snapshot alone gives
# 0.50-0.69. No fixed factor fits that spread, so the rule stays; `--retrain always` (or a
# scheduled retrain) covers what it misses. An age-matched reference (the test error per age
# bucket, weighted by the live videos' ages) barely helped on the same ten models (ratio
# 0.75-1.05, sd 0.099 vs 0.111; 1.5x caught 50% vs 47% on average): the spread is in which
# videos the test split holds, not their ages.
MIN_VIDEOS = 30
# Videos whose prediction isn't a number are left out of the live error (one made it NaN, an
# alarm nothing could clear); more than this share of them is itself "degraded".
MAX_UNSCORED = 0.1
SMALL_REFERENCE = "the training-time error is from too few videos"


@dataclass
class MonitorResult:
    since: pd.Timestamp
    n_videos: int
    live: dict[str, float] | None
    reference: dict[str, float] | None
    weekly: pd.DataFrame  # week, n, mae_log
    in_sample: bool = False  # some scored videos were in the model's training data
    split: str = "time"  # how the reference was measured
    new_channel_videos: int = 0  # not scored: from channels the model's data didn't have
    unscored: int = 0  # new videos whose prediction wasn't a number (not in ``live``)

    @property
    def verdict(self) -> str:
        total = self.n_videos + self.unscored
        if not self.live:
            if self.unscored >= MIN_VIDEOS:
                return (f"degraded: none of the {self.unscored} new videos could be scored "
                        "(predictions not finite); retrain")  # fmt: skip
            if self.unscored:  # one odd video among the first few is not a broken model
                return (f"too few new videos ({total}) to judge, and none could be scored "
                        "(predictions not finite); keep collecting")  # fmt: skip
            return "no new videos yet"
        if not self.reference:
            return "no training-time reference to compare with"
        live, ref = self.live["mae_log"], self.reference["mae_log"]
        if not np.isfinite(ref):  # its own test predictions weren't numbers: a broken model
            return ("degraded: the training-time error is not a number (the model's own test "
                    "predictions weren't); retrain")  # fmt: skip
        ref_n = self.reference.get("n_videos")
        if ref_n is not None and ref_n < MIN_VIDEOS:
            return f"{SMALL_REFERENCE} ({ref_n}) to judge by"
        if self.in_sample:
            return "not a fair test: the model was trained on some of these videos"
        if total >= MIN_VIDEOS and self.unscored > MAX_UNSCORED * total:
            return (f"degraded: {self.unscored} of {total} new videos "
                    "could not be scored (predictions not finite); retrain")  # fmt: skip
        if self.n_videos < MIN_VIDEOS:
            return f"too few new videos ({self.n_videos}) to judge; keep collecting"
        if not np.isfinite(live):  # NaN > 1.25 is False: not "healthy"
            return "degraded: the error could not be measured (predictions not finite); retrain"
        ratio = live / ref
        if self.split != "time":
            # a random split's test error is optimistic (channels on both sides), a channel
            # split's pessimistic (all unseen channels): neither is what new uploads face
            return (f"unclear: live error is {ratio:.2f}x the training-time error, but that "
                    f"was measured with a {self.split} split, not like for like")  # fmt: skip
        if ratio > DEGRADED_RATIO:
            return f"degraded: live error is {ratio:.2f}x the training-time error; retrain"
        return f"healthy: live error is {ratio:.2f}x the training-time error"


def monitor(
    predictor: Predictor, df: pd.DataFrame, since: pd.Timestamp | str | None = None
) -> MonitorResult:
    """Score the model on videos published after ``since`` (default: when it was trained)."""
    if predictor.target != "views":
        raise ValueError(f"this needs a views model; this model predicts {predictor.target}")
    created = predictor.meta.get("created_at")  # every saved model has one, unless hand-edited
    if since is None and not created:
        raise ValueError("the model's meta.json has no created_at: give since")
    since = pd.Timestamp(since or created)
    if since.tzinfo is None:
        since = since.tz_localize("UTC")
    df = add_channel_history(df)  # history may use any earlier video, old or new
    latest = df.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    new = latest[latest["published_at"] > since]
    if since >= _utc(created or since):  # a premiere fetched before training, published
        # after: it was trained on (an earlier since keeps such videos, flagged in_sample)
        first_seen = df.groupby("video_id")["fetched_at"].min()
        new = new[new["video_id"].map(first_seen) > since]
    new = new.reset_index(drop=True)
    split = predictor.meta.get("split", "time")
    # channels first collected after training are a new population, not drift: a time split's
    # reference is mostly channels the model had (unknown training time: all count as known)
    new_channel_videos = 0
    if created:
        known = set(df.loc[df["fetched_at"] <= _utc(created), "channel_id"])
        fresh = ~new["channel_id"].isin(known)
        new_channel_videos = int(fresh.sum())
        new = new[~fresh].reset_index(drop=True)
    # newest-snapshot-per-video test error, as scored here; older models only have the
    # all-snapshot one
    reference = predictor.meta.get("monitor_reference") or predictor.meta.get("metrics", {}).get(
        OURS_NAME
    )
    if new.empty:
        return MonitorResult(
            since, 0, None, reference, pd.DataFrame(columns=["week", "n", "mae_log"]),
            split=split, new_channel_videos=new_channel_videos,
        )  # fmt: skip
    q = np.log1p(predictor.predict_frame(new))
    mid = predictor.regressor.quantiles.index(0.5)
    ok = np.isfinite(q).all(axis=1)
    unscored = int((~ok).sum())
    if unscored:
        new, q = new[ok].reset_index(drop=True), q[ok]
    if new.empty:
        return MonitorResult(
            since, 0, None, reference, pd.DataFrame(columns=["week", "n", "mae_log"]),
            split=split, new_channel_videos=new_channel_videos, unscored=unscored,
        )  # fmt: skip
    y = log_views(new["views"].to_numpy())
    live = regression_metrics(y, q[:, mid], (q[:, 0], q[:, -1]))
    err = pd.DataFrame(
        {"week": new["published_at"].dt.tz_convert(None).dt.to_period("W").dt.start_time.dt.date,
         "abs_err": np.abs(q[:, mid] - y)}
    )  # fmt: skip
    weekly = (
        err.groupby("week")["abs_err"]
        .agg(n="size", mae_log="mean")
        .reset_index()
        .sort_values("week")
    )
    # any snapshot of a scored video fetched before training could have been trained on, not
    # just its latest one; with no training time, any may have been
    first_seen = df.loc[df["video_id"].isin(new["video_id"]), "fetched_at"].min()
    if created:
        trained_at = pd.Timestamp(created)
        trained_at = trained_at if trained_at.tzinfo else trained_at.tz_localize("UTC")
        in_sample = bool(since < trained_at and first_seen <= trained_at)
    else:
        in_sample = True
    return MonitorResult(since, len(new), live, reference, weekly, in_sample, split,
                         new_channel_videos, unscored)  # fmt: skip


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t if t.tzinfo else t.tz_localize("UTC")


def summary_dict(result: MonitorResult) -> dict[str, Any]:
    from .compare import json_safe

    return json_safe(
        {
            "since": str(result.since),
            "new_videos": result.n_videos,
            "new_channel_videos": result.new_channel_videos,
            "unscored_videos": result.unscored,
            "live": result.live,
            "training_time": result.reference,
            "verdict": result.verdict,
        }
    )
