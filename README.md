# YouTube Views Prediction Using Neural Networks — v2

[![CI](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/actions/workflows/ci.yml/badge.svg)](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/blob/main/LICENSE)

Predict how many views a YouTube video will get from things a creator knows **before
publishing**: title, description, tags, thumbnail, category, length, upload time and the
channel's size and recent track record. Instead of one number, you get a **range** (p10 / p50 /
p90). You also get:

* a **growth curve** (views after 1 day, 1 week, 1 year),
* an **explanation** of what pushes the prediction up or down ("your title ×0.4, your channel
  history ×1.8"),
* **title ideas** generated from your draft (optionally by Claude) and ranked by the model,
* **thumbnail A/B comparison** and the **best weekday and hour** to publish,
* for videos already live, a **forecast from early views** ("60K after 24 hours → ~270K after
  a year"),
* a **channel audit** of which past videos beat or missed expectations,
* the same model for **likes or comments** (`ytviews train --target likes`),
* a CLI, a web app, an HTTP API, batch CSV predictions and a shareable HTML report.

> **Looking for the original project?** v1 (the COMP 3106 course project) is preserved unchanged
> in [`legacy/`](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/tree/main/legacy), including its README, docs and `projectFinal.py`. If you have the
> JSON datasets v1 produced, you can import them into v2 with `ytviews import-legacy`.
> The original v1 docs overstate the code (they describe a Transformer with GloVe embeddings);
> [`legacy/README_fixed.md`](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/blob/main/legacy/README_fixed.md) describes what it really does, and
> `legacy/projectFinal_fixed.py` is a copy with v1's bugs fixed.

![Streamlit app](https://raw.githubusercontent.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/main/docs/images/app_predict.png)

## What's new in v2

| | v1 (`legacy/projectFinal.py`) | v2 (`src/ytviews/`) |
|---|---|---|
| **Target** | raw view count, MSE loss | `log1p(views)`, quantile (pinball) loss → p10/p50/p90 |
| **Uncertainty** | none | quantile heads that can't cross + conformal calibration (≈80% of outcomes land in the p10–p90 band) |
| **Text** | `Embedding(100000, 300)` trained from scratch per field (~30M params each) on a few hundred videos | pretrained sentence-transformer embeddings (offline TF-IDF+SVD fallback) |
| **Video age** | `today − publishedAt` measured at *training* time, so cached data silently aged | age measured at the moment views were fetched; repeat fetches build growth curves |
| **Channel signal** | subscriber count | subscribers, channel size, and a *past-only* prior from the channel's earlier uploads (the strongest signal for creators) |
| **Network** | separate BiLSTMs over title / description / channel name / category id | wide & deep: per-input towers, channel context gates the text representation, residual fusion, monotone quantile head, growth curve that can only rise with video age, seed ensemble; blended with LightGBM when that helps on an inner split |
| **Evaluation** | random split, tokenizer/scaler fit before splitting, no baselines | time / unseen-channel / random splits, everything fit on train only, compared against 4 baselines, permutation importance |
| **Data collection** | 2 API calls per video, `search.list` for uploads (100 units) | 50 videos per call, uploads playlist (1 unit), retries, quota budget, SQLite with snapshots |
| **Thumbnails** | not used | CLIP image embeddings, or offline image statistics (brightness, contrast, colourfulness, layout, and with `pip install 'ytviews[faces]'` face count, size and position) |
| **Explanations** | none (README listed "SHAP/LIME" as future work) | exact Shapley values over feature groups for every prediction |
| **Tuning** | hand-picked constants | `ytviews tune`: random search on an inner validation split |
| **Live videos** | not supported | early-views forecast, calibrated on held-out videos fetched at two ages |
| **Engagement** | listed as future work | `--target likes` / `--target comments` train the same model for engagement |
| **Usability** | edit the script, results printed | `ytviews` CLI, Streamlit app, FastAPI service + Dockerfile, HTML report, tests + CI |

There's also an offline `demo` command and a synthetic data generator, so the whole pipeline
runs without an API key.

## Quick start

```bash
git clone https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks.git
cd YouTube-Views-Prediction-Using-Neural-Networks
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"        # or just `pip install -e .` for the core
# once released on PyPI: pip install "ytviews[all]"

# 1. See everything work offline on synthetic data (≈1 min on a laptop CPU)
ytviews demo

# 2. Explore it in the browser
YTVIEWS_MODEL=models/demo streamlit run app/streamlit_app.py
```

With `YTVIEWS_MODEL` set, the app's model folder is fixed: loading a model runs code from its
files, so visitors of a shared app can't point it at another folder. Set
`YTVIEWS_ALLOW_MODEL_PATH=1` to choose the folder in the page.

Upgrading with models you trained earlier? A model saved before a feature change can't predict
until retrained; `ytviews doctor` and `ytviews models` point such models out, and
`ytviews update --model <folder>` retrains one with its saved settings.

Prefer reading to running? [`notebooks/walkthrough.ipynb`](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/blob/main/notebooks/walkthrough.ipynb) is the
same tour with its outputs saved: data, training, prediction, explanation, title comparison,
early-views forecast and the best-time heatmap.

### With real YouTube data

```bash
cp .env.example .env               # then paste your YouTube Data API v3 key into .env

ytviews doctor --online                             # check key, libraries, data, model
ytviews collect --seed-channels                     # v1's 23 channels, ~50 uploads each
ytviews collect --trending --region US --region GB  # trending videos + their back-catalogues
ytviews collect --query "minecraft" --query "cooking" --videos-per-channel 30
ytviews thumbnails                 # download thumbnails (no API quota)
ytviews shorts                     # flag which videos are Shorts (no API quota)
ytviews stats

ytviews tune --trials 20           # optional: find good hyperparameters → best_config.json
ytviews train --config best_config.json   # train, evaluate vs baselines, save models/latest
ytviews backtest --folds 4         # optional: is accuracy stable over time?
ytviews report --html report.html  # shareable results page
ytviews models                     # compare everything you've trained
ytviews experiments                # every training run so far, even overwritten ones
ytviews refresh                    # later: re-fetch stats → growth-curve snapshots → retrain
ytviews monitor                    # how the saved model does on videos newer than it
ytviews compare-models models/latest models/candidate   # is a retrain really better?
```

**Automatic collection:** add a `YOUTUBE_API_KEY` repository secret and the
[Collect data](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/blob/main/.github/workflows/collect.yml) workflow refreshes the dataset every Monday and
Thursday. It keeps the database on a separate `ytviews-data` branch. Regular refreshes are what
make `ytviews track` calibrated, because they record each video at several ages. You can also
run it by hand from the Actions tab, optionally with trending videos and thumbnails.

The default daily API quota is 10,000 units. With batching, `collect --seed-channels` costs
roughly 50 units, and a `search` query costs 100 per page of 50 videos (up to 3 pages, until
it has found 25 channels). `--quota-budget` stops collection before you
hit the limit, and channels collected in the last day are skipped (`--skip-fresh-days`).

### Making predictions

```bash
ytviews predict --title "I Survived 100 Days in Minecraft" --category 20 \
    --subscribers 250000 --recent-views 180000,95000,240000,130000 --duration 900 \
    --thumbnail thumb.jpg

# or let it look up your channel's stats and recent uploads:
ytviews predict --title "I Survived 100 Days in Minecraft" --channel-id UCxxxxxxxxxxxx

ytviews compare "I Survived 100 Days in Minecraft" "Minecraft Hardcore Ep. 12" \
    "$1 vs $10,000 Minecraft Build" --subscribers 250000 --category 20   # which title?
ytviews explain --title "Minecraft Hardcore Ep. 12" --subscribers 250000 --category 20
ytviews suggest --title "Minecraft Hardcore Ep. 12" --subscribers 250000 --category 20 [--llm]
```

Or do all of that at once. `plan` ranks title ideas, your thumbnails and every publish slot in
the coming week. It then predicts the best *combination* together, so interactions count. It
tries every subset of those changes, so it never recommends something worse than your draft. It
also splits the gain between the changes it suggests:

```bash
ytviews plan --title "Minecraft Hardcore Ep. 12" --subscribers 250000 --category 20 \
    --thumbnail a.jpg --alt-thumbnail b.jpg --alt-thumbnail c.jpg \
    --alt-title "I Survived Hardcore Minecraft" --timezone America/New_York --html plan.html

# keep score: record the plan, publish, collect, then see how predictions held up
ytviews plan --title "..." --channel-id UCxxxxxxxxxxxx --record
ytviews plans --review        # also part of `ytviews update`
```

For a video that's already live, and for planning:

```bash
ytviews track --title "I Survived 100 Days in Minecraft" --views 60000 --hours 24 \
    --subscribers 250000 --category 20                   # where will it end up?
ytviews when --title "..." --subscribers 250000 --timezone America/New_York   # best slot
ytviews compare-thumbnails a.jpg b.jpg c.jpg --title "..." --subscribers 250000
ytviews grid -t "Title A" -t "Title B" --thumbnail a.jpg --thumbnail b.jpg --subscribers 250000
ytviews thumbnail-tips a.jpg --title "..." --subscribers 250000 --save edits/  # brighter? more contrast?
ytviews track --video-id VIDEO_ID                        # same, from a stored video's latest snapshot
ytviews pulse --channel-id UCxxxxxxxxxxxx                # live: how your newest uploads are pacing
ytviews schedule planned_videos.csv --timezone Europe/London  # one per day, most total views
ytviews outliers --channel-id UCxxxxxxxxxxxx             # your over/under-performers
ytviews channel-report --channel-id UCxxxxxxxxxxxx --timezone Europe/London  # shareable page,
                                                         # incl. where recent uploads are heading
                                                         # and which title words beat expectations
ytviews batch planned_videos.csv --out predictions.csv   # columns = VideoInput fields
```

Output from the synthetic demo model (`ytviews demo`):

```text
"I Survived 100 Days in Minecraft" after 7 days:
  ~235.7K views
  80% range: 93.6K - 595.6K

Expected trajectory:
  day    1:   43.4K  (17.2K - 109.7K)
  day    7:  235.7K  (93.6K - 595.6K)
  day   90:  364.9K  (144.9K - 921.9K)

1.  256.4K  (100% of best)  $1 vs $10,000 Minecraft Build
2.  235.1K  ( 92% of best)  I Survived 100 Days in Minecraft
3.  120.0K  ( 47% of best)  Minecraft Hardcore Ep. 12

A video with average inputs after 7 days: ~145.4K views
  channel size       x1.51   +++
  publish time       x0.76   --
  title text         x1.17   +
  ...
  channel history    not given

After 24 hours the model expected ~44.9K views; you have 60.0K (1.34x ahead of pace).
Forecast:
  day    7:  322.4K  (248.9K - 432.4K)
  day   90:  499.7K  (385.7K - 670.1K)
  day  365:  555.4K  (428.7K - 744.8K)
```

`suggest` rewrites your draft with common title patterns and, with `--llm`, also asks Claude
(`claude-opus-5-5`, needs `ANTHROPIC_API_KEY`) for ideas that stay true to the video. The model
then ranks every candidate. It can't judge whether a title is honest, so check the winner.

From Python:

```python
from ytviews.predictor import Predictor, VideoInput

p = Predictor.load("models/latest")
video = VideoInput(
    title="I Survived 100 Days in Minecraft",
    category_id="20",
    subscribers=250_000,
    recent_video_views=[180_000, 95_000, 240_000],
    thumbnail_path="thumb.jpg",
)
p.predict(video)  # [Prediction(low=..., median=..., high=..., coverage=0.8)]
p.trajectory(video)  # DataFrame: days → low / median / high
p.compare_titles(video, ["Title A", "Title B"])
p.explain(video).effects  # group, log_effect, factor
```

### HTTP API and Docker

```bash
ytviews serve --model models/latest          # http://127.0.0.1:8000/docs
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"title": "I Survived 100 Days in Minecraft", "subscribers": 250000, "category_id": "20"}'

docker build -t ytviews .
docker run -p 8000:8000 -v "$PWD/models:/app/models" ytviews
```

Endpoints: `/plan`, `/thumbnail-tips`, `/predict`, `/compare`, `/explain`, `/suggest`, `/track`, `/publish-times`,
`/model`, `/health`. The server picks up a model retrained, exported or copied in place (`ytviews update`,
`export-onnx`, `rsync`) without a restart: files finished more than a few seconds ago are loaded on the next request,
files still being written once they have stayed unchanged for 2 s. Requests never wait on a reload, since the
previous model answers until the new one is ready, and if the new files don't load it keeps serving the previous
model and logs one warning.

Before exposing the API beyond your own machine (the Docker image listens on all interfaces):

* set `YTVIEWS_API_KEY`; every endpoint except `/health` then requires `X-API-Key: <value>`;
* set `YTVIEWS_CORS_ORIGINS=https://your.site` if a web page calls it from the browser;
* leave `YTVIEWS_ALLOW_LLM` unset unless you want callers to spend your Anthropic credits on
  Claude title ideas (the web app hides its Claude toggles without it too); the API
  ignores it unless `YTVIEWS_API_KEY` is also set, and runs at most two such calls at once.
  The web app has no access control, so on a shared server (`YTVIEWS_MODEL` set) it also
  needs `YTVIEWS_APP_ALLOW_LLM=1`, and it too runs at most two at once;
* on a shared web app (`YTVIEWS_MODEL` set) each visitor's saved drafts are their own, kept
  for their browser session; set `YTVIEWS_SHARED_DRAFTS=1` if the server has one user and
  the drafts should go to `$YTVIEWS_DRAFTS` (default `~/.ytviews/drafts.json`);
* set `YTVIEWS_API_DOCS=0` to hide the interactive docs and schema (`/docs`, `/openapi.json`),
  which stay public even with an API key.

Inputs are size-limited, and uploaded thumbnails must be complete JPEG, PNG or WebP images of
at most 2 MB and 4096x4096 (other formats Pillow can read, such as EPS or TIFF, are refused). Thumbnails are
sent as `thumbnail_base64`.

**Serving without PyTorch (ONNX).** `ytviews export-onnx -m models/latest` writes the network
as `network.onnx`; with `YTVIEWS_BACKEND=onnx` (or no PyTorch installed) predictions run on ONNX
Runtime instead, matching PyTorch to about 1e-6 and roughly 10x faster for single predictions on
CPU. `Dockerfile.serve` builds an API image without PyTorch. The offline encoders are needed for
that (`ytviews train --encoder tfidf --image-encoder stats`), since sentence-transformers and CLIP are
PyTorch models themselves; without PyTorch, a model that uses them is refused when it loads.
`export-onnx` checks the export against PyTorch and removes it if they differ by more than 1e-3.
Each prediction uses at most 4 threads (the CPUs the process may use; set `YTVIEWS_ONNX_THREADS`
to change it), since the API runs several requests at once.
An export is tied to the network it was made from: copying a retrained model over without its
new export makes the ONNX backend refuse the old one, and `ytviews update` exports again when
the model it replaces had one. A model folder is loaded with pickle (`joblib`), which can run
code, so only load model folders you trust.

## How it works

```
                 ┌──────────────── features (fit on training rows only) ────────────────┐
 title ─────────►│ sentence embedding (MiniLM, 384-d)  │ or TF-IDF word+char n-grams → SVD │
 description+tags│ sentence embedding                  │                                    │
 category ──────►│ learned embedding                                                       │
 channel ───────►│ log subscribers, channel size, avg views/video (excluding this video)    │
 past uploads ──►│ median / mean / max / spread of log views of the last 10, upload gap    │
 timing ────────►│ log age, hour & time of year (cyclic), weekday (cyclic+flags), holidays │
 format/style ──►│ duration, Shorts, captions, HD, title length/caps/emoji/"vs"/"$"/"?"... │
 thumbnail ─────►│ CLIP image embedding  │ or brightness/contrast/colour/layout statistics  │
                 └───────────────────────────────────────────────────────────────────────────┘
                                                   │
          ┌────────── deep ──────────┐             │            ┌─── wide ───┐
          │ text towers ─► × gate(channel context)│            │  linear on │
          │ numeric+category towers ─► concat ─► 2 residual blocks          │  all inputs│
          └───────────────────┬───────────────────┘            └─────┬──────┘
                              └──────────────► + ◄──────────────────┘
                                               ▼
                    monotone quantile head: p10 ≤ p50 ≤ p90  (of log1p views)
                                               +
          growth curve in video age: Σ w_k(video) · sigmoid((log age − c_k) / s_k),  w_k ≥ 0
```

* **Growth curve:** video age is hidden from the rest of the network and enters only through
  a learned growth curve whose weights are non-negative, so predicted views can only rise as a
  video gets older, at a pace that depends on the video. Before this, 8% of predicted steps
  along a video's life went *down*. In a 4-fold rolling backtest on the synthetic data it
  also lowered the network's error (0.797 → 0.786 MAE). LightGBM gets the same constraint,
  which needs Huber loss instead of L1; together they took the blend from 0.755 to 0.740
  (backtest on the earlier version of the synthetic data, with few young videos).
* **Young videos:** the growth curve also has a launch term, `s · log(1 − exp(−days / τ))`
  with a learned `s ≥ 0` and a per-video `τ`. Right after upload, views grow roughly in
  proportion to time, so predictions keep falling for ages younger than anything in training.
  Below LightGBM's youngest training age (trees are flat beyond their data) the blend extends
  it along the network's growth curve. Without these, a 1-hour-old video got the same
  prediction as a 7-day-old one. For held-out videos under a day old, the bias fell from
  7× too high to 1.2× (log error 2.0 → 0.54). The synthetic videos grow with this same
  shape, so expect a smaller gain on real data.
* **Out-of-range inputs:** the model records the range of age, subscribers, recent views,
  length and channel size it was trained on. A prediction outside it comes with a note, such
  as "subscriber count (10.0B) is above anything in the training data (max about 6.0M), so
  this prediction is an extrapolation", in the CLI, the app and the API.
  Per-feature periodic embeddings of the numeric inputs (`numeric_embedding="periodic"`) were
  tried too and made it worse here (0.70 → 0.73), so they are an option, not the default.

* **Gating:** the channel context scales the text representation, so the model can learn
  "this kind of title works for *this kind of channel*". This is a lighter version of v1's
  planned feature-interaction layer.
* **Missing-context augmentation:** during training, 30% of videos also appear with their
  channel history removed, and 15% without their thumbnail. That way the model still predicts
  well when you only know a subscriber count. These copies get a lower loss weight and are kept
  out of early stopping and calibration.
* **Blend:** the network's median is mixed with a LightGBM model when an inner split of the
  training data says that helps (the two make different mistakes). The range around the
  blended median reuses the network's half-widths, stretched by a separate factor for each
  side. The factors are calibrated on that inner split so that about 10% of outcomes fall below
  p10 and 10% above p90, even when errors are lopsided.
* **Early-views forecast:** how much of an early lead or lag persists is measured on held-out
  videos that were fetched at two ages (`ytviews refresh` creates these), and very early
  surprises count for less. A forecast only hours ahead stays next to the views just seen,
  with a narrow range, then moves to the measured persistence and its width. On the synthetic data, calibrated on half of the
  held-out videos and scored on the other half (121 pairs, the early snapshot mostly under
  3.2 days), the forecast's log error is 0.141, against 0.536 for the model without the
  early views and 0.147 for assuming the early lead stays exactly as it is; its p10–p90
  range covers 88% (measured on the earlier version of the synthetic data).
* **Embedding cache:** pretrained text and image embeddings are cached on disk by content hash
  (`~/.cache/ytviews`; `YTVIEWS_CACHE=0` turns it off), so retraining, tuning and backtests
  don't re-encode the same titles and thumbnails.
* **Shorts and languages:** whether a video is a Short comes from `ytviews shorts` when it has
  run (the API doesn't say), otherwise from its length. The video's language is a feature, and
  `--encoder sbert-multi` embeds titles in 50+ languages in one space. Collect non-English
  videos with `ytviews collect --language ''`.
* **Channels without history:** when only a subscriber count is known, the channel's typical
  views are estimated from it, using a relation learned on the training data, instead of being
  filled with the global median. Before this, a subscribers-only prediction barely reacted to
  channel size.
* **Explanations:** with ~10 feature groups, every on/off combination fits in one batch, so the
  Shapley values are exact. The baseline is an average video *of the same age*.
* **Ensemble + early stopping:** 5 networks trained on different validation splits are
  averaged. Their held-out errors set the conformal widening of the p10–p90 band.
* **Leakage guards:** likes and comments are never inputs, because they're outcomes. The
  channel prior uses only *earlier* uploads, and the channel's average excludes the video being
  predicted.

## Results

`ytviews train` writes `report.md`, `report.png`, `MODEL_CARD.md` (intended use, data,
scores, limitations), `test_predictions.csv` and `meta.json` next to the model, and `ytviews report --html` turns them into a shareable page. The table below uses
**synthetic data** (`ytviews synth --now 2026-12-30T09:45:00Z`, time-based split), so it shows the machinery working, not
real-world accuracy. For real numbers, `ytviews benchmark` does the whole job with your API key:
it collects a dataset within the daily quota (run it on a few days to grow it), trains with a
time split and an unseen-channel split, and writes `models/benchmark/REAL_RESULTS.md` with
both tables and a short one to paste here.

| model | MAE (log) | R² (log) | median factor error | within 2× | p10–p90 coverage |
|---|---|---|---|---|---|
| **ytviews (network + LightGBM blend), tuned** | **0.497** | **0.883** | **1.52×** | **73%** | 87% |
| neural net only, tuned | 0.507 | 0.876 | 1.53× | 74% | 86% |
| LightGBM (all features) | 0.550 | 0.856 | 1.58× | 68% | – |
| ridge (all features) | 0.609 | 0.808 | 1.60× | 65% | – |
| channel heuristic | 0.727 | 0.744 | 1.80× | 56% | – |
| global median | 1.566 | −0.093 | 4.09× | 26% | – |

*Median factor error 1.52× = the typical prediction is within ~1.5× of the true view count.
A second training seed gives 0.502 for the blend (87% coverage). The test set is the newest
videos, and over a third of them are under a week old, as in a real collection of recent
uploads. Regenerated in December 2026 on fixed synthetic data: earlier versions had view
counts that went down between snapshots for a fifth of videos and uploads out of date order,
and before that, leaks (a video's own future views in its channel average, channel history
taken after publishing). Re-measured once more after the synthetic channels got a snapshot
from the previous refresh, as real collections have. Numbers across those versions aren't
comparable. Re-measured in January 2027 with the current code. The synthetic data is dated
relative to when it's generated, so `--now` pins it: without it, a later run gets other
weekdays and hours of day for the same uploads, and other numbers (generated on 1 January
2027: blend MAE 0.52–0.53, coverage 77–80%).*

The synthetic data includes videos whose views keep growing or fade over months, which no
pre-publication signal can predict; that sets a floor on the error. The network alone and
LightGBM trade places depending on the split (here the network is clearly ahead of LightGBM), and
their blend (70% network here, chosen on an inner split) is at least as good as either. The
blend's p10–p90 range is re-calibrated on that inner split too; here it covers 87% of outcomes
(87% with the second seed too), above the 80% target, so the range is a little wide. That
is the cost of calibrating without the test set: the smaller inner-split model errs more on
its validation videos (MAE 0.59) than the final model does on the test videos (0.50),
while its ranges are only ~5% wider, so the stretch fitted there is too generous here, mostly
on the low side (4–5% of outcomes fall below p10, 8–9% above p90). It errs on the safe side;
on your own data, check the coverage in the training report, which also breaks it down by
channel size and video age (82–91% across those groups here, widest for the smallest
channels).
`ytviews tune` (16 trials, scored on an inner validation split that never touches the test
set) chose the settings used. On real data, compare against the baselines
yourself: they are in every report for that reason.

A single split can be lucky, so `ytviews backtest` repeats it at four points in time (train on
everything before each cutoff, test on the next slice). On the same synthetic data:

| model | mean MAE (log) over 4 folds | spread (std) | within 2× |
|---|---|---|---|
| **blend** | **0.555** | 0.039 | 68% |
| neural net only | 0.571 | 0.041 | 68% |
| LightGBM | 0.611 | 0.053 | 65% |
| channel heuristic | 0.751 | 0.012 | 53% |

*(Tuned settings, 5-network ensembles. Each fold tests the next 365–366 videos by publish date.
The blend's mix is chosen in each fold as training chooses it: 40%, 50%, 60% and 70% network.
Counting each test video once, by its newest snapshot, gives nearly the same means: blend
0.552, neural net 0.569. Re-measured in January 2027 with the current code.)*

The blend wins in every fold. The tuning chose its settings on some of these videos, so the
same backtest was run with the untuned defaults: blend 0.559, neural net 0.569, LightGBM 0.607
(the network alone then edges the blend in one fold, 0.578 to 0.580). Tuning barely moves
these figures, so the comparison is not an artefact of it. The learned models are weakest in the earliest folds, where they
have the least training data, and best in the latest; the channel heuristic changes less.

![Report](https://raw.githubusercontent.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/main/docs/images/report.png)

On the synthetic data the network recovers what was planted: channel size first, then channel
history and video age (how far into its launch curve a video is), then title wording and
thumbnail design. It finds the planted publish-time effect only partly: US afternoons and
evenings +22% over nights (planted +42%) and weekends +8% (planted +16%), averaged over two seeds
and nine example videos (measured on the earlier version of the synthetic data). Timing is a small effect next to channel size and history, so treat
`ytviews when` as a tie-breaker. For comparison, v1 reported a log-scale MAE
of 1.73 on 552 videos, with a random split and no baseline. That number isn't comparable to the
table above (different data and split), but `ytviews train --split random` reproduces v1's
setup if you want a like-for-like run.

## Commands

| command | what it does |
|---|---|
| `ytviews collect` | `--channel ID`, `--seed-channels`, `--trending [--region]`, `--query TEXT` |
| `ytviews refresh` | re-fetch stats for every stored video (adds snapshots) |
| `ytviews import-legacy FILE...` | import v1 JSON caches |
| `ytviews thumbnails` | download thumbnails for stored videos (no quota) |
| `ytviews shorts` | detect which stored videos are Shorts via youtube.com (no quota) |
| `ytviews export FILE` | dataset to `.csv` / `.parquet`, optionally with engineered features |
| `ytviews stats` | dataset summary |
| `ytviews doctor` | check API key, optional libraries, data and model (`--online` tests the key) |
| `ytviews tune` | hyperparameter search → `best_config.json` |
| `ytviews backtest` | rolling-origin evaluation over several time cutoffs |
| `ytviews models` | trained models side by side |
| `ytviews experiments` | the experiment log: settings and scores of every training run |
| `ytviews train` | `--split time\|channel\|random`, `--encoder auto\|sbert\|sbert-ft\|sbert-multi\|tfidf`, `--image-encoder auto\|clip\|stats\|stats+faces\|none` (add `+ocr` for thumbnail text), `--config` |
| `ytviews plan` | everything at once for a draft: best title, thumbnail and time, predicted together (`--html`) |
| `ytviews predict` / `compare` | single prediction + trajectory / rank candidate titles |
| `ytviews explain` | what pushes a prediction up or down |
| `ytviews pulse` | live: fetch a channel's newest uploads and forecast each from its views so far |
| `ytviews track` | forecast a live video from its views so far (`--video-id` for a stored one) |
| `ytviews plans` | plans saved with `plan --record`; `--review` compares each published one with the views it really got |
| `ytviews schedule` | spread several planned videos over the coming days, one per day, for the most total views |
| `ytviews when` | best weekday and hour to publish |
| `ytviews compare-thumbnails` | rank alternative thumbnails |
| `ytviews grid` | score every title x thumbnail pair, flagging pairs that work better (or clash) together |
| `ytviews thumbnail-tips` | try simple edits of one thumbnail (brightness, contrast, saturation, sharpness) and rank them against it |
| `ytviews outliers` | stored videos that beat or missed expectations |
| `ytviews channel-report` | one-page HTML report for a channel: uploads vs expectations, where recent uploads are heading, title words that work, best times |
| `ytviews update` | routine upkeep: refresh, Shorts + thumbnails, monitor, retrain with the previous settings if degraded or saved by an older ytviews with different features (`--retrain auto\|always\|never`) and keep the new model only if it isn't worse on videos neither model has seen, rewrite reports |
| `ytviews calendar` | plan the order, spacing (`--min-gap`) and hour of up to 8 uploads over at most 60 days (including the span `--min-gap` forces) for the most total views, using the model's days-since-last-upload effect |
| `ytviews compare-channels MINE OTHER...` | your channel next to others (collected first): size, upload pace, performance against the model, title/length/timing/thumbnail style, and what the channels beating the model do differently |
| `ytviews export-onnx` | export the network to ONNX, to serve without PyTorch (`YTVIEWS_BACKEND=onnx`, `Dockerfile.serve`) |
| `ytviews benchmark` | real-data benchmark: collect with your API key (resumable, quota-aware), train on time and unseen-channel splits, write `REAL_RESULTS.md` |
| `ytviews digest` | a one-minute Markdown summary of a channel's week: growth, how new uploads are pacing, surprises, what to try next (`update --channel` writes one too) |
| `ytviews monitor` | accuracy on videos published after the model was trained; says when to retrain |
| `ytviews compare-models A B` | which of two models is better on the same unseen videos, with a paired 95% interval (bootstrapped over channels, whose videos share their errors) |
| `ytviews batch` | predictions for every row of a CSV |
| `ytviews suggest` | generate and rank title ideas (`--llm` adds Claude's) |
| `ytviews serve` | HTTP API |
| `ytviews report` | print the saved evaluation report, or `--html FILE` for a web page |
| `ytviews synth` / `demo` | synthetic dataset / full offline run |

## Project layout

```
src/ytviews/
  youtube.py     quota-aware YouTube Data API client (batching, retries, parsing)
  collect.py     collection strategies (channels, trending, search, refresh)
  store.py       SQLite storage with per-fetch snapshots; v1 JSON import
  features.py    feature engineering, past-only channel history, FeatureBuilder
  text.py        sentence-transformer / TF-IDF+SVD text encoders
  images.py      CLIP / image-statistics thumbnail encoders
  model.py       ViewsNet (wide & deep, gated fusion, monotone quantile head + growth curve)
  train.py       ensemble training, early stopping, conformal calibration
  baselines.py   global median, channel heuristic, ridge, LightGBM
  evaluate.py    splits, metrics, permutation importance
  pipeline.py    train → evaluate → report → save
  predictor.py   load a model; predict / compare titles / trajectory
  explain.py     exact group-Shapley explanations
  nowcast.py     early-views forecast and its calibration
  analysis.py    channel outliers, batch CSV predictions
  backtest.py    rolling-origin evaluation
  monitor.py     accuracy on videos newer than the model
  channel_report.py  per-channel HTML report
  planner.py     plan a video: titles, thumbnails, publish slot combined; schedule; calendar
  blend.py       network + LightGBM blend (no PyTorch needed)
  onnx_backend.py ONNX export and torch-free inference
  ocr.py         thumbnail-text features (RapidOCR)
  compare.py     compare two models on unseen videos; the retrain gate
  digest.py      weekly Markdown summary of a channel
  competitors.py your channel next to others
  benchmark.py   real-data benchmark: collect, train on two splits, write results
  drafts.py      saved drafts for the web app
  cache.py       on-disk cache for sentence-transformer / CLIP embeddings
  suggest.py     rule-based + Claude title ideas, ranked by the model
  tune.py        hyperparameter search
  api.py         FastAPI service
  report_html.py shareable HTML report
  synthetic.py   synthetic data with a known generating process
  cli.py         `ytviews` command
app/streamlit_app.py   web UI
notebooks/             executed walkthrough (rebuild: python notebooks/build_walkthrough.py)
.github/workflows/     CI (Python 3.10, 3.12, 3.13), docs site, PyPI release, scheduled collection
Dockerfile             API image (also runs the web UI)
Dockerfile.serve       slim API image that serves an ONNX export without PyTorch
mkdocs.yml, docs/      documentation site (CLI reference generated from the code)
tests/                 offline test-suite (fake API, synthetic data)
legacy/                the original v1 project, untouched, plus a corrected copy
                       (projectFinal_fixed.py, README_fixed.md)
```

## Development

See [CONTRIBUTING.md](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/blob/main/CONTRIBUTING.md) for the ground rules (offline tests, no leakage,
baselines in every comparison).

```bash
pip install -e ".[dev,gbm,app,api,llm]"
pytest            # ~6 min, fully offline (the Claude API and YouTube API are faked)
ruff check . && ruff format --check .
```

## Troubleshooting

Start with `ytviews doctor`: it checks the installed extras, the database and the model, and
says what to do about each problem. The usual messages:

| You see | What it means | What to do |
|---|---|---|
| "trained by an older ytviews with different features" (CLI, app, or a 503 from the API) | The model's feature set changed in an upgrade, so it can't predict | `ytviews update` retrains it with its saved settings and swaps it in when done |
| "the model ... could not be loaded" from `update` | Either the model came from an incompatible ytviews (then `update` retrains it), or a package it needs is missing here | For a missing package, install the extra the error names, e.g. `pip install 'ytviews[gbm]'` for LightGBM; `update` never retrains over a model just because of that |
| "Local quota budget of ... units reached" | Collection stopped at `--quota-budget` (9,000 by default), before YouTube's 10,000-unit daily limit | Carry on tomorrow; already-collected channels are skipped (`--skip-fresh-days`). Raise the budget only if nothing else uses your key's quota |
| "YouTube API daily quota exhausted" | YouTube's own daily limit is spent (a search page costs 100 units) | Wait until it resets (midnight Pacific time) |
| Many videos "unknown" in `ytviews shorts` | youtube.com redirected somewhere other than a video page, such as the cookie-consent page some regions get | Run it from another network later; only unknown videos are re-checked (`--recheck` re-checks all) |
| A `drafts.json.corrupt-<time>` file next to your drafts | The drafts file couldn't be parsed when the app saved, so it was kept aside instead of overwritten | Open it to recover what you need; the app carries on with a fresh file |
| Title ideas but none from Claude, with a warning | `suggest --llm` couldn't reach the API or found no key | Set `ANTHROPIC_API_KEY` (and `pip install 'ytviews[llm]'`) |

## Limitations and next steps

* **Selection bias:** API sampling over-represents active, discoverable channels. Use
  `--split channel` for a more pessimistic estimate of performance on new creators.
* **Snapshot timing:** channel size is stored at every fetch. Training uses each channel's
  subscriber count *at the video's publish time* (what you'd know before publishing),
  interpolated between snapshots or extrapolated from the channel's growth rate, bounded to a
  year and 10x. With a single snapshot per channel, it falls back to the count at fetch time,
  so keep collecting for a few weeks to get growth estimates. The same goes for the channel's
  earlier uploads: each counts with its last snapshot from before the video went up, but with a
  single snapshot that count is from later, so the history looks a little more predictive in
  training than it is for a draft.
* **Metadata is as last fetched:** title, description, tags, captions and thumbnail are the
  video's current ones, so a video retitled or given captions after it took off trains as if it
  had them from the start.
* **History covers stored uploads only:** a channel's earlier uploads and the gap since the last
  one come from the videos in the store, and collection filters by language and views (and the
  trending source samples only hits). At prediction the live context uses all recent uploads,
  so for heavily filtered channels the two differ.
* **Unseen categories:** a category no training video had is read as "unknown", which the model
  never saw in training; such predictions lean on the other inputs.
* **Replaced thumbnails:** a thumbnail is downloaded once. If a creator later changes it on
  YouTube, the stored file (and so every view count since) is the old image until
  `ytviews thumbnails --overwrite` downloads them all again.
* **Past live streams and premieres** are collected as ordinary uploads: once a broadcast ends,
  the API reports it like any video, and its age counts from when it was scheduled rather than
  from when it aired.
* **Not yet run on real data in this repo:** the numbers above are synthetic (this repo has no
  API key). `ytviews benchmark` produces the real ones. Pretrained encoders
  (sentence-transformers, CLIP) are wired in and tested with stand-ins, but the bundled results
  use the offline fallbacks.
* **Outliers are in-sample** when the model was trained on the same videos; for a cleaner
  audit, train with `--no-refit` (time split) so the saved model hasn't seen the test-period
  uploads; the channel report still warns that it may have been trained on older ones.
* **Optional extras, not the default:** `--encoder sbert-ft` fine-tunes the title encoder on
  your training titles (it learns what a title adds beyond channel, timing and format). On the
  earlier synthetic data it beat the frozen sentence-transformer (MAE 0.662 vs 0.683) but not
  TF-IDF (0.617), whose keyword features suit the templated synthetic titles; judge it on real data
  with `ytviews compare-models`. One caveat: the encoder is fine-tuned on the same training
  rows the network then learns from, so their title embeddings carry a little of their own
  answer; on test videos they can't, which can make the network over-trust titles and the
  ranges a bit narrow. Fitting the encoder out-of-fold would remove that; check coverage in the
  report before relying on it. `--image-encoder stats+ocr` (or `clip+ocr`,
  `pip install 'ytviews[ocr]'`) adds thumbnail-text features: word count, text area and overlap
  with the title. The synthetic thumbnails carry no text, so it is untested on real ones.

See [CHANGELOG.md](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/blob/main/CHANGELOG.md) for what changed between v1 and v2.

## License & acknowledgements

MIT — see [LICENSE](https://github.com/morganwhite13/YouTube-Views-Prediction-Using-Neural-Networks/blob/main/LICENSE). Built on the YouTube Data API v3, PyTorch, scikit-learn,
sentence-transformers, LightGBM and Streamlit. Original v1 by
[Morgan White](https://github.com/morganwhite13).
