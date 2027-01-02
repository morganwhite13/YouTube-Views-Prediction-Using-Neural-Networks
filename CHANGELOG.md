# Changelog

## 2.0.0 (unreleased)

A rewrite of the project as the `ytviews` package. The original is kept in `legacy/`.

**Modelling**
- Predicts `log1p(views)` (or likes/comments with `--target`) as calibrated p10/p50/p90 ranges.
- Wide-and-deep PyTorch network with gated text/context fusion and a monotone quantile head,
  ensembled and blended with LightGBM when an inner split shows that helps.
- Inputs: sentence-transformer or TF-IDF text embeddings (multilingual option), CLIP or
  offline image statistics for thumbnails (with optional face features), channel size and
  past-only channel history, publish time, length, Shorts flag and language.
- Video age enters through a monotone growth curve, so predicted views never fall as a video
  ages (8% of predicted steps did before); lower backtest error too. Periodic numeric
  embeddings are available as an option. LightGBM is constrained the same way (Huber loss,
  since L1 can't take monotone constraints), so the blend keeps the guarantee.
- The blend's range is calibrated separately below and above the median, as a stretch of the
  network's half-widths (held-out coverage 77.7% -> 79.9% at the same seed; target 80%).
- Missing channel history is estimated from subscribers; training augments rows without channel
  context or thumbnails so partial inputs still predict well.
- Leakage-safe evaluation: time / unseen-channel / random splits, four baselines, rolling
  backtests, permutation importance, monitoring on videos newer than the model.

**Data**
- Quota-aware YouTube client (50 ids per call, uploads playlists, retries, budgets); SQLite
  store with a snapshot per fetch; Shorts detection and thumbnail download without quota;
  import of v1 JSON caches; CSV/Parquet export; scheduled collection workflow.

**Tools**
- Web app: saved drafts (sidebar; `~/.ytviews/drafts.json` or `YTVIEWS_DRAFTS`), every
  prediction's range explained in plain words with its held-out coverage, and the Plan tab as a
  four-step flow (result, what to change, expected growth, download or save as a draft).
- `ytviews benchmark` runs the real-data path end to end: quota-aware, resumable
  collection (seed channels plus trending in several regions), Shorts and thumbnails, training
  on a time split and an unseen-channel split, and a `REAL_RESULTS.md` write-up.
- `ytviews compare-channels` compares your channel with others on size, pace,
  performance against the model and style, with hints from the channels that beat the model.
- `ytviews calendar` plans the order, spacing and hour of several uploads exactly (dynamic
  programming over order and days), scoring each with its gap since the previous upload.
- `ytviews digest` writes a short weekly Markdown summary per channel (subscriber and view
  growth from snapshots, new uploads' pace, out-of-range surprises, best slots and title
  words to try); `update --channel` writes it next to the channel report.
- `ytviews compare-models A B` compares two models on videos neither has seen (paired
  bootstrap over videos). `update` uses the same check before replacing a model: a retrain
  that does worse on held-out videos the current model never saw is discarded (`--no-keep-better`
  turns this off).
- `ytviews grid` scores every title x thumbnail pair together and flags pairs that do
  better or worse together than their separate effects suggest.
- CLI: predict, compare titles and thumbnails, explain (exact group-Shapley), suggest titles
  (rules, optionally Claude), forecast live videos from early views, best publish time,
  outliers, channel report, batch predictions, tuning, experiment log, doctor.
- `plan` ties the tools together for a draft: explanation, title ideas, thumbnail ranking
  and publish slot, with the winning combination predicted jointly (CLI with HTML output,
  `/plan` endpoint, app tab). `update` chains refresh, enrichment, monitoring, retraining
  when degraded, and reports. Channel reports forecast recent uploads from their early views
  and list title words that beat expectations; `pulse` does the forecast live from the API.
- `schedule` assigns several planned videos to days (one per day) to maximise total predicted
  views; `track --video-id` forecasts a stored video from its latest snapshot.
- Explanations can be relative to another video; `plan` uses this to split its uplift between
  title, thumbnail and publish time, and adopts the best subset of the changes.
- Streamlit app, FastAPI service (optional API key, CORS, input limits), Dockerfile, HTML
  reports, model cards, walkthrough notebook.

- Young videos: the synthetic data now has recent uploads with twice-weekly refresh snapshots,
  the growth curve has a launch term so predictions keep falling below the youngest training
  age, and the blend extends LightGBM along the network's growth curve there. A 1-hour-old
  video no longer gets the same prediction as a 7-day-old one; for held-out videos under a day
  the bias fell from about 7x to 1.2x.
- Predictions note when an input is outside the training range (CLI, app and API).

- Title rewrites read as titles: sentence-style drafts ("Why I Quit My Job") only get
  rewrites that wrap a sentence, "I tried X" drafts reuse X as the topic, drafts that already
  have a format ("$1 vs $10,000 ...", "... review") get no second one, and lower-case drafts
  get a title-cased version.

- `thumbnail-tips` tries simple edits of a thumbnail (brighter, more contrast, more
  saturated, sharper, and the opposites) and ranks them against the original; also as the
  `/thumbnail-tips` API endpoint and in the app's Compare tab.
- The API refuses thumbnails above 4096x4096, read from the header before decoding.
- Cleared pandas 3.1 and GitHub Actions Node 20 deprecation warnings.

- `plan --record` saves a plan; `plans --review` (and `update`) links it to the published
  video by title and compares it with the views it really got. A plan stores its predicted
  range by age, so it is scored on what it predicted, not on a model since retrained on the
  video itself.

**Robustness** (from a review of the whole package)
- Second review (the newer tools): an early snapshot paired with a later channel snapshot no
  longer counts the video's own future views in its channel average; the digest with an end
  date ignores later snapshots; digest surprises and competitor scores use the channel's full
  history, as training does; the calendar measures each gap between the two scheduled uploads
  (exact search over the last video too) and reads a naive `--last-upload` in `--timezone`;
  same-named competitor channels stay separate; concurrent draft saves no longer race; `grid`
  ignores repeated options; OCR skips images PIL can't read; fine-tuning follows `--target`;
  re-saving a model removes the whole old ONNX export.
- Training rows now see the channel as it was at publish time: each earlier upload counts
  with its views when the video went up (not its latest count, fetched later), and the
  channel's video count leaves out uploads made after the video.
- Training reports (Markdown and HTML) show the range's coverage by channel size and video age,
  flagging groups that miss 80% by more than their noise.
- The `ocr` extra installs on Python 3.13 (RapidOCR's newest release there is 1.2.x; the
  extra asked for 1.3+), and CI now tests 3.13 as well as 3.10 and 3.12.
- Tests are now guaranteed offline: a session fixture refuses any connection or DNS lookup
  beyond this machine (proxy variables cleared) and fails the test that tried. It caught
  `benchmark` reaching youtube.com from its CLI test; `benchmark` gains `--no-enrich`.
- Faster predictions: a single prediction 90 → 26 ms and `plan` 1.45 → 0.50 s, with identical
  results. The holiday feature is vectorised, the numeric features are built once per call
  (they were built again for the range notes), and scaling/imputation run in numpy.
- The early-views forecast's range now widens with how far ahead it reaches. One fixed width
  covered 91% of outcomes a short way ahead but 57% at the longest horizons (held-out synthetic
  pairs); scaled, 82% and 72%, with the same overall coverage and narrower near-term ranges.
- README results regenerated with the current code, weekday flags included (tuned, two seeds,
  4-fold backtest): blend MAE 0.500/0.494 with coverage 81%/84%, backtest 0.615 ± 0.094,
  winning every fold. About the previous 0.493, which the since-fixed leaks had flattered.
- Training ~40% faster (51 → 31 s on the synthetic set): thumbnail statistics are remembered per
  file for the run instead of being decoded again for every split, augmented copy, blend choice
  and refit (20,000 decodes, 43% of the time). Results are unchanged.
- One flag per weekday alongside the cyclic day-of-week: a sine/cosine pair can't form a step
  like weekday vs weekend. Over four seeds accuracy is unchanged (MAE 0.497 → 0.496) and the
  planted weekend effect is recovered twice as well in every seed (0.026 → 0.054 of 0.15 in log
  views), which the best-time, schedule and calendar tools rely on. Saved models need
  retraining: `ytviews update` now detects a model from an older feature set and retrains it
  with its saved settings (with `--retrain never` it stops and says so). `ytviews doctor` fails
  on such a model and `ytviews models` marks it "(retrain)".
- The HTTP API reloads the model when its files change, so `ytviews update` takes effect without
  a restart. New files are loaded at once if they were finished more than 2 s ago, otherwise
  once they have stayed the same for 2 s (so never half-saved, even when copied with
  `rsync -a`); the ONNX export counts too. `ytviews update` swaps a promoted model in with two
  renames, so the folder is never seen half-deleted. The Streamlit app keeps only the current model in
  memory. Requests never wait while a
  working model is loaded: it answers during the save and during the one reload, and if the new
  files don't load it keeps serving, warns once and doesn't retry until they change. An outdated model gets a clear
  503, the app and the CLI a clear message, instead of a traceback per request.
- `ytviews pulse` on a channel with no uploads said nothing useful and crashed (KeyError); it now
  prints "No uploads younger than …".
- Property-based tests (Hypothesis) fuzz predictions, age monotonicity, JSON round-trips,
  publish-time grids in every timezone, the API with random JSON, live forecasts (ordered,
  never below the views seen), explanations (effects add up to the prediction) and calendars
  (every video once, minimum gap kept, in odd timezones).
- Data: a legacy import no longer overwrites fresher rows; `refresh` saves after each batch so
  a quota error keeps the work done; snapshot times are stored in UTC; interrupted thumbnail
  downloads leave no partial file; channel averages leave out the video's own views.
- Channel statistics are kept per fetch (`channel_stats`), and each video snapshot is paired
  with the channel snapshot nearest in time, so old snapshots no longer train on today's
  subscriber count. Existing databases are backfilled from their stored channel row.
- Subscribers are estimated at each video's publish time from the channel's growth between
  snapshots (bounded extrapolation outside them), matching what a creator enters before
  publishing; `subscribers_at_fetch` keeps the measured count.
- Season features: time of year (cyclic) and a flag for publishing within 3 days of a
  widely observed fixed-date holiday (New Year, Valentine's, Halloween, Christmas). Part of
  the "publish time" group in explanations. Models saved before this need retraining.
- Optional title-encoder fine-tuning (`--encoder sbert-ft`): MiniLM plus a linear head trained
  on the training titles' residual log views (after a ridge model of the other features); the
  tuned weights are saved with the model. Synthetic data: MAE 0.662 vs 0.683 frozen.
- Optional thumbnail-text features (`--image-encoder stats+ocr` / `clip+ocr`, RapidOCR, works
  offline): word count, text area, has-text and overlap with the title, cached by file content.
- Days since the channel's previous upload is a feature (past uploads only; worked out from
  `recent_video_age_days` and the publish time at prediction, or given as
  `days_since_last_upload`).
- Tools: publish-time grids skip hours a daylight-saving jump removes; plans recorded by
  another version still load; booleans from the database parse correctly.
- Interfaces: the API bounds tag lengths, dates, counts and hours, and answers an unknown
  timezone with a 422; CLI flags override `--config`; bad timezones and a non-views model in
  `track` give clean errors; `update` works before a model exists; the app reloads a retrained
  model and labels likes/comments models correctly.
- Channel report, digest and competitor comparison use the channel's subscriber count at its
  latest fetch, not the estimate at its last upload (out of date for a channel that grew since);
  the "when to publish next" grid predicts with that count too. The publish-time heatmap keeps
  24 columns on daylight-saving days, and `schedule` reads the clock once.
- Training no longer crashes when every description is empty (common on Shorts channels): the
  TF-IDF encoder falls back to a constant column. `tune` rejects `--trials 0` up front and casts
  tuned values by their declared type (a base config with `"weight_decay": 0` kept 0). Face
  features count a thumbnail that vanished mid-run as missing instead of caching it under a
  made-up key.
- YouTube client: channel search reads up to 3 pages until it has the channels asked for (one
  page of 50 videos often held a dozen channels, so `--query` collected far fewer than
  `channels_per_query`), stopping early when a page finds no new channel. Retries cover
  transport errors (sockets, httplib2, requests, google-auth), server errors and YouTube's per-user rate-limit 403s, but not
  bugs, which used to wait ~15 s of back-off before surfacing. The
  CLIP image encoder works when sentence-transformers doesn't report its dimension.
- OCR honours `YTVIEWS_CACHE=0`, and a thumbnail the OCR engine chokes on counts as unreadable
  instead of stopping the run. A cached embedding of the wrong length (a model swapped under the
  same name) is re-encoded instead of crashing.
- Quantile settings are checked up front (distinct, with 0.5 and one on each side, sorted if
  given in another order, as before; calibration
  widens the outer two, so `(0.5, 0.9)` used to shift the median itself), and calibration keeps
  any number of quantiles ordered. A training run whose validation loss is never finite (NaN in
  the data, divergence) stops with a clear message instead of a TypeError.
- "Days since the last upload" is right for a video that is already out (`track`): the time
  since publishing is subtracted, and it is unknown if the newest upload came later. Recent
  uploads' ages are floored at one hour as in training.
- Shorts detection treats a redirect anywhere but `/watch` (YouTube's cookie-consent page in
  some regions) as unknown, instead of marking every video "not a Short".
- Saved drafts: a corrupt drafts file is kept aside (`drafts.json.corrupt-<time>`) when saving,
  and an unreadable one stops the save, instead of either being overwritten with just the new
  draft; the file is UTF-8 on every platform (emoji titles failed on Windows), files an older
  version wrote in the Windows encoding still load, and an undecodable one is never re-saved
  garbled; a plan saved for a long title no
  longer replaces the draft of the same title.
- `suggest --llm` without an API key falls back to the rule-based ideas with a warning instead of
  crashing; the "emphasised word" idea capitalises a whole word ("iPhone PHONES", not "iPHONE");
  a CSV row without a title is named in the error; `benchmark` doesn't re-collect trending
  channels it collected in the last day.
- Digest: a period of 30 days or more lists uploads older than 30 days (it said none had a
  snapshot), with the forecast horizon in the header; with `--end`, the subscriber count and
  change ignore channel snapshots from after the period.
- `ytviews update` also retrains a model that no longer loads at all (saved by a ytviews whose
  classes or layers changed), reusing the settings in its `meta.json`, and `doctor`/`models`
  flag it. A model that fails to load for another reason (an optional package missing on this
  machine) is reported with the package to install, never retrained over.
- Faster TF-IDF text encoding: each distinct title and description is encoded once (training
  data repeats them for every snapshot and augmented copy). On the bundled synthetic database
  (6,022 rows, 1,402 distinct titles) encoding goes from 0.84 s to 0.05 s a pass, and a
  training run encodes about 30 times; predictions are bit-identical.
- README (and the docs home page): a Troubleshooting section mapping the messages users see
  (outdated or unloadable model, quota, unknown Shorts, a kept-aside drafts file, no Claude key)
  to what they mean and what to do.
- HTTP API hardening: uploaded thumbnails must be JPEG, PNG or WebP (Pillow also opens EPS,
  which it decodes with Ghostscript where installed) and are fully decoded on arrival, so a
  truncated one is a 422 rather than a 500 or a silently ignored thumbnail; a non-ASCII API key
  is a 401, not a 500; a model from an incompatible ytviews, or one served with ONNX before
  `export-onnx`, gets a 503 that says what to do; responses never fail on a NaN ratio; repeated
  503s no longer keep earlier requests' data alive in memory.
- Predictions: the gap since the last upload uses the newest upload from *before* the video
  (one that came after no longer makes it unknown), needs only the uploads' ages, and is 0, not
  unknown, for a video planned right after an upload. A planned video now counts itself in the
  channel's video count, as training does (+1.7% for a channel's second video, under 1% from
  five videos up). `update` also retrains over a damaged `meta.json` or a model from an
  incompatible LightGBM or pickle version.
- Training: when the inner split leaves too few rows to choose the network/LightGBM mix (for
  example most videos sharing the newest publish date), the network is used alone instead of
  crashing; and rows whose network range collapsed no longer stretch every blended range
  (each half-width is floored at a tenth of its typical size, which never binds on the bundled
  data: the saved model's predictions are bit-identical).
- Features, from a deep review of `features.py`: a video's channel average no longer includes
  views of uploads that came after it (a later viral video raised every earlier video's
  average, in test rows too, which flattered the time-split score: 0.490 → 0.499 MAE on the
  synthetic data once fixed); at prediction time a published video's channel history skips
  uploads that came after it, and upload ages are matched to the views given; length-based
  Shorts use 60 s before 2024-10-15 and 3 minutes after; videos without a channel id no longer
  share one channel's history. Retrain to pick these up.
- The channel report, `next_video` and the competitor report's views per subscriber use the
  newest channel snapshot that shows a subscriber count, rather than the one matched to the
  most recently fetched video (which could be months old, or hidden).
- When youtube.com is unreachable, the Shorts check and thumbnail download stop after 8
  network errors in a row (instead of one timeout per stored video, hours for a large store),
  so `update` and `benchmark` skip them as intended, and `ytviews shorts`/`thumbnails` say so.
- Importing several v1 files keeps each file's subscriber count as a snapshot (only the first
  was kept for a channel already stored, so growth couldn't be estimated), and a newer file
  updates a channel row that came from an older one.
- `track`: with `--title/--views/--hours` the video is dated `--hours` ago, not "published
  now" (publish hour, channel count and history were those of a planned upload, and its own
  views could enter its history); a live video's own entry in the channel's list (within an
  hour of its publish time) is never part of its history or gap; `--video-id` and the channel
  report's live uploads count earlier uploads as they were when the video went up, and no
  longer drop them when the database is old. The nowcast's refit intercept uses the mean, as
  the fit does, so the stored range stays centred.
- Publish times: `when`, `plan` and the reports compare slots by hour and day only. The gap
  since the channel's last upload is held at its first-slot value (it used to grow by up to
  a week across the grid, so a later slot could win on the gap alone), and `plan` keeps the
  draft's gap for every version, so a new publish time is credited to "publish time" in the
  uplift breakdown. Multi-week `schedule` and `calendar` grids are built over local calendar
  days, so a daylight-saving change can no longer skip a day (which could crash the
  assignment). `Predictor.publish_times` takes `days=`.
- Weekly digest: surprises and title-word lifts use each video's channel history as of its
  publish date (they used today's counts of earlier uploads); "views gained" and the
  subscriber change need a baseline snapshot from within one period of its start (an older
  one counted months of growth as the week's) and a channel snapshot inside the period (else
  the change is unknown, not +0); channel figures from snapshots after the period are
  replaced by the newest earlier ones; "Try next" is planned from the digest's end date.
- `ytviews monitor` compares live error with a reference scored the same way (each test video
  once, at its newest snapshot), saved by `train` as `monitor_reference`; models saved
  before keep the old all-snapshot reference.
- The retrain gate never promotes a candidate whose predictions are missing or not finite
  (NaN compared as "not clearly worse", so a diverged retrain replaced a working model); the
  comparison says it could not be scored. The paired bootstrap runs in chunks, so comparing
  on a large database no longer needs gigabytes of memory.
- `compare-channels`: "vs model" uses channel history as of each publish date; upload pace is
  measured over the same recent uploads as the other metrics (old uploads made a weekly
  channel look idle); share metrics need a 10-point gap to be a hint (one Short in 30 uploads
  isn't a style); channels without a stored title are named by their id, not "nan".
- `ytviews outliers`, `channel-report` and the reports `update` writes use channel history as
  of each publish date (from every snapshot), like the digest; the channel report picks each
  video's newest snapshot (it took an arbitrary one).
- Every text file ytviews reads or writes (reports, HTML pages, JSON) is UTF-8, so `R²` and
  `×` survive on Windows, where the locale encoding garbled them or failed after training.
- `benchmark` keeps what it collected when the API errors part-way (for example a wrong
  `--region`: the codes are ISO, `GB` not `UK`) and carries on with a hint, instead of
  stopping with a traceback.
- Streamlit app: recent-upload views typed with thousands separators (`12,345`) are read as
  one number each (they were split into 12 and 345, so predictions came out ~100x too low),
  and the app says how many it read; NaN, infinite and negative values are ignored with a
  warning. Loading a draft resets fields the draft lacks and ignores out-of-range values
  instead of crashing; a model that fails to load (for example mid-retrain) shows a message,
  not a traceback; a plan is flagged stale when the model, timezone, titles or thumbnails
  change; edited Compare titles survive a title change; the model report reads as UTF-8.
  The app needs Streamlit 1.50 or newer (it uses chart `sort=` and `width="stretch"`).
- `suggest --llm` also falls back quietly when the SDK's missing-key message names
  credentials rather than authentication.
- HTML model report: the verdict compares a blended model with the best real baseline, not
  with its own network (which read as "0.020 lower" when the gap was 0.300); the range label,
  target coverage and ⚠ marks follow the model's quantiles instead of assuming p10–p90/80%;
  the scatter plot no longer crashes when every value is in one decade. The model, channel
  and plan pages declare UTF-8, so `×`, `–` and `10³` survive being opened from disk or email.
- Early-views forecast: an early lead or lag now persists in full at the start of the
  forecast and fades (or grows) with how far ahead it reaches. The old fit applied one damping
  at every horizon, so the forecast for two hours ahead could jump far from the views just
  observed. On held-out synthetic pairs the new form's error is also lower. Models saved
  before keep their fitted form.
- `POST /track` (and `Predictor.track`) without `published_at` treats the video as published
  `observed_age_days` ago, as `ytviews track` does, instead of as a planned upload published
  now (another upload on the channel, the current hour and weekday).
- `backtest` scores the blend the way training makes it: the network/LightGBM weight is chosen
  on an inner split of each fold (it was fixed at 50%), and LightGBM uses the config's
  `augmented_weight`. The row is now called `blend`, and the fold log names the weight.
- Thumbnails: one huge image (a Pillow "decompression bomb"), a very wide and thin image, or a
  missing path stored as pandas' `NA` (string or Arrow columns) counts as an unreadable
  thumbnail instead of stopping training or prediction. Face features of an image that
  became unreadable mid-run are marked missing, not cached as "no faces".
- Thumbnail text (OCR): words in any script count (`été`, `日本語`; only ASCII did, so
  non-English thumbnails read as having no text). Cached readings are kept per OCR settings
  version, so they are read again once after this update. A model trained before this update
  sees slightly different text features for non-English thumbnails; retrain to match.
- TF-IDF text features: when every word is rare, the character n-grams are kept instead of
  falling back to no title features at all.
- `--encoder sbert-multi` is recorded as `sbert-multi` (it was saved as `sbert`, so `update`
  retrained with the English-only model); `update` takes the encoder from the loaded model,
  which also fixes models saved before.
- The fine-tuned title encoder returns an empty 2-D batch for no titles (it crashed).
- A `.env` file in the current directory is read when ytviews is installed normally (it was
  only found from inside the source checkout).
- Synthetic data: cumulative views never go down (a fifth of repeat snapshots had fewer views
  than the one before), each channel's uploads are in date order, and no upload is dated in
  the future. Benchmarks on the synthetic data were re-run; see the README.
- Early-views forecast: back to fitting how much of an early surprise persists directly, with
  a forecast only hours ahead ramped in from the views just seen. On the corrected synthetic
  data the horizon-decay form was worse (log error 0.146 vs 0.141); models saved with it keep
  working.
- Saved drafts: a file with a byte-order mark (Windows Notepad) is read instead of being moved
  aside as corrupt; a UTF-8 file with one damaged byte is no longer read as the Windows code
  page (which garbled every accent for good on the next save); files from older ytviews on
  Windows still load on Python 3.15's UTF-8 mode; two long titles that share their first 80
  characters get separate drafts; a save retries briefly when Windows has the file open.
- Typed view counts: `12,345, 6,789` is two numbers (a comma and a space separate the list)
  and Indian grouping (`1,00,000`) is one; both used to be split at every comma.
- Splits: a time split where many videos share the cutoff date (dates without times) splits
  them by id instead of leaving no test set; a channel split of a single channel no longer
  crashes, so the inner blend split falls back to the network alone, and `train` and `tune`
  say plainly when there is too little data to split.
- Channel average views (training): the video's own views are taken from its first snapshot
  at or after the channel totals were fetched, not the nearest one (an earlier snapshot left
  the video's later views in "the other videos"); uploads that came after it are subtracted
  with their views at that fetch, not today's (which clipped the average to 0 against an old
  channel snapshot); rows without a recorded channel snapshot use the channel's newest fetch
  as the time of its totals. Retrain to pick this up; the synthetic data is unaffected.
- Store: a video published after its channel's last snapshot (a trending hit from a channel
  not refreshed lately) no longer gets a channel average of 0; such totals don't count the
  video, and the first snapshot after publishing is used when there is one. A channel
  snapshot with no numbers (a v1 record without a subscriber count) is not stored, and ones
  stored earlier are ignored, so they no longer blank a video's subscribers. Opening a
  database no longer writes to it, so read-only files and reads during a collection work.
  A missing snapshot time is refused instead of stored as "NaT" (which hid the video).
- Collection: `--skip-fresh-days` now applies to `--trending` and `--query` runs too; failed
  API calls count toward `--quota-budget` (YouTube charges them); running out part-way
  through searches or trending regions still samples the channels already found; one bad
  trending region or category is skipped instead of ending the run; searches ask for the
  `--language` being kept (they always asked for English); and a network outage stops the run
  instead of being logged once per channel behind a "success".
- API: requests no longer add to the on-disk embedding and OCR caches or the in-memory
  thumbnail memo (any caller could fill the disk, and the caches kept other people's
  unpublished drafts); a model that fails to load for any reason answers 503 without being
  reloaded on every request (each reload held a lock the other requests queued behind);
  `recent_video_age_days` must have one age per `recent_video_views` entry (out of step, the
  video itself could land in its own channel history).
- Saving a model writes every file beside it first and moves them in only when all are
  written, so a save that fails part-way (full disk, a killed `update`) leaves the old model
  whole instead of a mix of new and old files that still loads.
- Command line: no trained model, a mistyped `--config` or CSV, non-numeric
  `--recent-views`, an unreadable thumbnail, a bad `--split`/`--target`, a non-ISO
  `--fetched-at`, a bad `monitor --since` and `report --html` without a model are now one-line
  errors instead of tracebacks (an unreadable thumbnail used to be scored as none at all).
  `ytviews synth --db` refuses to delete a database of collected data without `--overwrite`.
  `refresh` reports running out of quota and keeps what it fetched; `update` carries on with
  its offline steps when the network or the API key fails. `--recent-views` with
  `--channel-id` no longer pairs your numbers with the API's upload ages. A model swap that
  fails part-way puts the old model back, and `doctor` reports a model folder without its
  network instead of calling it fine (or crashing on a partial `meta.json`).
- Web app: the "Also ask Claude" toggles only appear when the server sets
  `YTVIEWS_ALLOW_LLM=1`, as in the API (any visitor could run up paid calls); 0 subscribers
  means a brand-new channel, not "unknown"; titles with `$`, `*` or `_` are shown as typed
  in the plan and in messages (they rendered as maths or formatting); plans name thumbnails
  as uploaded, not by their temporary files; an unreadable upload is refused instead of being
  scored as no thumbnail; a stale plan no longer draws the current model's curve or saves the
  current form under its title; a hand-edited draft with an infinite or huge number loads
  with the default instead of breaking the session.
- `plan --record` refuses a plan from a likes or comments model (its review would compare
  real views with predicted likes).
- Drift alarm and retrain gate: a model whose live (or training-time) error is not a number
  is reported as degraded and retrained, instead of "healthy: live error is nanx"; a
  candidate whose held-out predictions are not numbers is never promoted, even when no
  videos are shared to compare on; a working candidate replaces a current model whose
  predictions are not numbers (it used to be kept, with "the retrained one did worse").
- Upload calendar: it now maximises total views, as it says (it maximised their product,
  which could pick a plan with fewer views), and keeps `--min-gap` from `--last-upload`
  too; a last upload already scheduled for later is planned after instead of being scored
  as a same-day gap.
- Channel report and digest: today's subscriber count is the newest channel snapshot (a row
  without a channel time could win); the "when to publish next" grid counts the days since
  the last upload up to now, not to the last fetch; a channel with fewer uploads than twice
  `top` no longer lists the same videos as both its biggest wins and misses.
- `compare-channels` no longer says your channel "does as well as the others" when it could
  not be scored against the model.
- Title terms ("what's working") keep accented and non-Latin words whole ("canción" was
  shown as "canci"); first-person drafts give clean topic ideas ("I tried the iPhone 17 for
  30 days" now suggests "Is iPhone 17 Actually Worth It?", not "Is The iPhone 17 for 30 Days
  Actually Worth It?"); batch CSVs read `history_as_of_publish` yes/no like the other
  yes/no columns (it failed with a float error).
- `tune` records everything that decides which rows it scored on (split, test size, split
  seed, target, snapshots), and `train --config` warns when any differ: `train --split
  channel --seed 7` on a config tuned with seed 42 used to test, silently, on channels the
  tuning was scored on.
- `--encoder sbert-ft` with a likes or comments target fine-tunes only on videos whose count
  is public; hidden counts were trained toward "an average title", pulling real titles'
  embeddings toward the mean.
- Training with `augmented_weight: 0` no longer turns the network into NaN: a batch of
  augmented rows only (weight 0/0) is skipped. The blended range applies the same minimum
  half-width at prediction time as in calibration, so a side the network's calibration
  collapsed no longer gives a range that ends at the median.
- `meta.json` describes the encoders the saved model actually uses (after the refit on all
  data) and records what was asked for; `update` retrains with the request, so a first run
  made before thumbnails were cached no longer switches thumbnails off for good.
- `--split channel` works when some videos have no channel id (an old import): each is its
  own group (it crashed inside scikit-learn).
- Predictions for a single video: a live video's channel average leaves out its own views
  and later uploads, as in training (it counted both); a channel with 0 views averages 0,
  not "unknown"; a stored history (`history_as_of_publish`) gives the gap as its newest
  age (it came out unknown); recent views and ages of different lengths are refused instead
  of silently mixing in the video itself; a publish-time grid from an older snapshot (the
  weekly digest) counts ages and uploads from that snapshot (new `VideoInput.as_of`), and a
  naive `start` is local time in the grid's zone, not the server's.
- Features: a numeric column that never varied in training is left unscaled even when
  pandas reports its std as float noise (1e-15) rather than 0 (any other value at prediction
  hit the clip limit, e.g. subscribers when training on one channel snapshot); when training
  almost always knew the Shorts flag (after `ytviews shorts`), an input without it uses the
  length rule as if known instead of an "unknown" the network barely saw.
- Store and collection: a v1 import that left a channel with no counts no longer makes
  every later open of the store write (failing on a read-only copy, or while `collect`
  holds the lock); a v1 snapshot with fewer views than one fetched before its date (a copied
  or checked-out file's time, not the fetch's) is left out instead of becoming the video's
  latest count; `refresh` updates channels first and videos stalest first, so a run cut
  short by quota carries on where the last one stopped instead of redoing the same videos.
- API: a JSON `Infinity` or `NaN` in a request is a 422, not a 500 (the error reply echoed
  the value back, which JSON can't hold); subscribers, channel video count and channel total
  views have upper limits (an infinite one passed validation); `/plan` names uploaded
  thumbnails in its changes without rewriting a recommended title that happens to contain
  a temporary file's name.
- Early-views forecast and digest: a forecast only hours ahead has a narrow range (it kept
  the width fitted for 50% further on, while its median already stayed near the views just
  seen); a live video without a publish time is dated from the video's own clock (`as_of`),
  not today's; the digest says when its upload forecasts are uncalibrated, as the channel
  report and CLI do; a digest for a past period estimates each video's subscribers from
  channel snapshots on or before its end, not from growth measured after it.
- Model checks: `compare-models --json` and `monitor --json` write missing numbers as
  `null`, not a bare `NaN` that jq and `JSON.parse` reject; the keep-better gate clips the
  candidate's saved predictions at 0 views like the current model's, so it isn't charged for
  below-zero medians the current model is spared; the competitor report says its
  expectations are in-sample whenever the compared uploads were collected before the model
  was trained (a `--no-refit` model saw most of them too).
- Title suggestions keep the draft's meaning: a blank draft gets none (it got
  `" - Here's What Happened"`); a removed episode marker between separators leaves one
  (`Minecraft | Finale`, not `Minecraft | | Finale`); a question's `?` and a leading minus
  sign (`-40 Degrees`) are kept; templates don't repeat the topic's last word
  (`... Challenge Challenge`); "daily" inside a topic (`Cheap Daily Vitamins`) no longer cuts
  it short. A drafts file that can't be read or decoded is a clear message in the app, naming
  the file, instead of a traceback on every save (the file is still never replaced).
- Thumbnails: face, CLIP and OCR features are computed from the very bytes their cache key
  hashes, so a thumbnail re-downloaded mid-run is never cached under another image's key;
  when OCR fails on a readable thumbnail its text counts as unknown (the thumbnail as
  missing) rather than "no text", and it is tried once per run instead of once per row.
- Evaluation: backtest folds split videos published at the same moment (date-only imports)
  at a fold edge, so a whole tied day no longer lands in training and leaves the next fold
  empty or lopsided (folds with distinct publish times are unchanged); `ytviews benchmark`
  skips a split that can't be trained (a channel split with too few channels) and still
  writes `REAL_RESULTS.md` for the others, noting the skipped one.
- Command line:
  - `collect` and `refresh` say "couldn't reach the YouTube API" (exit 1) for a bad key or
    no network instead of a traceback, and `collect` counts what it stored before a quota
    stop (it printed "Stored 0").
  - `collect` refuses `--videos-per-channel 0` (it marked channels collected without
    storing any), `--quota-budget 0`, and `--region` / `--category` without a source that
    uses them.
  - `update` keeps going when offline (httplib2's errors are not OSErrors) or without the
    `youtube` extra, tries thumbnails even when youtube.com is blocked, and no longer ends
    in a usage error after reviewing plans with a likes or comments model.
  - `doctor` reports a damaged `meta.json`, a file that isn't a database and a model that
    can't load (a missing package) as FAIL lines; `models` skips `update`'s hidden working
    folders and damaged ones.
  - `batch` says a CSV has no rows instead of a KeyError.
- Web app:
  - Comparing thumbnails with one unreadable upload compares the readable ones (it was a
    traceback).
  - Saving or deleting a draft on a read-only or full disk shows a message, not a
    traceback; loading a draft that was deleted in another tab keeps the form as it is
    (it reset every field to the defaults).
  - A plan made earlier describes its range for the days it was made for, not the slider's
    current value.
- Training: a model saved without a refit (`--no-refit`) records the train split it was
  trained on in its metadata and model card, not the whole dataset with the test videos.
- Channel report:
  - The "when to publish next" grid reads a channel that hasn't been refreshed for a while
    as it was at its last snapshot: its uploads' views are paired with their ages then (they
    were read as that many days older, making the channel look weaker), while the gap since
    the last upload still counts to now. It also uses the channel's video count and total
    views, as training does.
  - "Still growing" leaves out uploads that are no longer young by today (a store not
    refreshed for months listed them with forecasts for dates already past).
  - The in-sample caveat appears whenever the model was trained after the channel's videos
    were collected, not only after a refit on all data.
- `batch` accepts an `as_of` column (it was read as a number and failed).
- Plans and calendars:
  - Reviewing a plan saved without its trajectory re-predicts it with the channel as it was
    when the plan was made (its recent uploads were counted as coming after the video and
    dropped, so the range was wrong).
  - `calendar` with a start date counts every gap and upload age from that start (the
    pairwise scores used today's clock), and refuses more than 60 days (a year of 8 videos
    meant millions of predictions and never finished).
- The channel grid after a partial refresh ages each upload at its own snapshot, and a
  timezone-less `now` no longer crashes `live_uploads` (both from round 87's change).
- Settings: relative `YTVIEWS_DATA_DIR` / `YTVIEWS_MODEL_DIR` paths in `.env` are relative
  to the `.env` file, so running from a subfolder (a notebook) finds the project's database
  and models instead of creating empty ones there; `~` means the home folder.
- Fixes to this release's own changes: uploads refreshed after the channel's newest one
  are aged at their own snapshot too; the channel report says the model "may have been"
  trained on the videos unless it was refit on all data; `doctor` also reports a database
  that fails while being read (not only while opening).
- `outliers` lists each video once (a channel with few videos showed its misses under "beat
  expectations" too), and its in-sample note works like the channel report's: "may have
  been trained on these videos" for a model without a refit, none for videos collected
  after the model was made.
- Training inputs from channels with several snapshots (real collections refreshed over
  time; the synthetic data has one snapshot per channel, so its inputs and the README
  figures are unchanged):
  - The channel average is unknown, not inflated, when the channel's totals come from well
    after the video's last snapshot (a young viral video's own later views counted as "the
    other videos"), and unknown, not 0, when the totals don't fit together.
  - Subscribers at publish time rise from the last snapshot before it no faster than the
    existing growth cap, so a video's own subscriber surge doesn't raise its input.
  - The video count at publish counts the stored uploads since an old channel snapshot.
- The synthetic data gives each channel a snapshot from the previous refresh too (45 days
  earlier: the uploads out by then and their views then), as a real refreshed store has, so
  training exercises the multi-snapshot channel inputs. Accuracy is unchanged within seed
  noise (blend MAE, two seeds, same data otherwise: 0.491/0.485 before, 0.491/0.489 after).
- README results re-measured on the new synthetic data (16-trial tune, two seeds, 4-fold
  backtest): blend MAE 0.494/0.500, network 0.505, LightGBM 0.551; backtest 0.543 ± 0.041,
  winning every fold. The p10–p90 range covers 88% with both seeds (83–93% by segment),
  above the 80% target. The early-views forecast figures are from the earlier data.
- README explains the range's over-coverage, measured: the inner-split model the range is
  calibrated on errs 16% more on its validation videos (blend MAE 0.59) than the final model
  on the test videos (0.49–0.50), with ranges only ~5% wider, so the low side misses 4–5%
  instead of 10%. Left as is: correcting it would need the test error at training time.
- Collection:
  - `collect --trending` with an invalid or restricted API key reports the API error (exit 1)
    instead of "stored 0 videos": skipping a refused chart is kept for single region or
    category pairs, not when every pair is refused.
  - Running out of quota on a search's second or third page keeps the channels its earlier
    pages found (100 units each) and samples them before stopping.
  - The offline cutoff for Shorts checks and thumbnail downloads also stops a run that loses
    its connection part-way (it used to apply only before the first success, so an outage
    cost one timeout per remaining video), and a thumbnail server answering 404s for removed
    videos counts as reachable.
  - `ytviews benchmark` downloads thumbnails when youtube.com is blocked (the Shorts check
    and the downloads are separate steps, as in `update`).
- With more than three quantiles (`--config` with e.g. 0.1, 0.45, 0.5, 0.55, 0.9), the
  blended range no longer pushes the inner quantiles away from the median: the floor on a
  side's width, a tenth of the outermost quantile's typical width, applies to the outermost
  quantiles only. The default three-quantile models are unchanged.
- Features:
  - Estimating a channel's typical views from its subscribers (for inputs without upload
    history) needs at least 5 channels of different sizes in training. A model trained on
    one growing channel fitted that channel's growth as the relation, and a 1M-subscriber
    input then landed far outside anything seen; it uses the median there now.
  - A video given without its length is "Short or not: unknown", not a known long-form video
    (with the Shorts flags all known in training, the missing flag was vouched for).
  The README data's model inputs are identical, so its figures stand.
- Predictions for videos already out, or published "now", get the channel inputs training
  gives them:
  - Upload ages without their views no longer crash the prediction; the channel's video
    count leaves out uploads after the video whether or not a total is given, never below 1.
  - A channel total smaller than the uploads taken out of it gives an unknown average, not 0.
  - A publish time a moment in the past ("publish now") counts as now: the video is added to
    the count, and an upload from minutes before stays in its history and gap.
  - Recent views given without ages for a video already out get a note on the prediction
    (its own and later uploads can't be told apart), and `subscribers` is documented as the
    count at publish time.
  - Saving a model removes an old ONNX export before moving the new files in, so a save
    stopped part-way can't leave the old export to load with them.
- The early-views forecast (`track`):
  - Models calibrated on too few snapshot pairs for the scaled range now ramp their fixed
    range in near term too, so a forecast hours ahead is no longer as wide as one months out.
  - Views under an hour old are refused (the model's ages start at an hour, so earlier views
    were compared with an hour's worth and read as behind pace); the API asks for at least
    1 hour and the digest skips such uploads.
  - A `published_at` that is not in the past, with views already counted, is refused rather
    than scored as a planned upload.
  - The caveats a prediction carries (inputs outside the training data, recent views without
    ages) now come with the forecast too, in the CLI and the API's `notes`.
- The weekly digest, the channel report's live uploads and `track --video-id` score a stored
  upload with the channel figures training gives it: the video count and average views at
  publish, from training's own code. Before, the channel's total views were left out (the
  average read as unknown) and the count was the one at the latest fetch.
- `ytviews pulse` passes the channel's total views and their fetch time too, so live uploads
  get training's count and average at publish rather than an unknown average.
- A stored video with no channel id (an old import) gets no channel history or gap, as in
  training, instead of the other channel-less videos as its channel's uploads.
- The channel report's in-sample caveat checks every upload it scores, not only the newest
  30: a model trained on the older ones no longer passes as out-of-sample.
- `compare-models` and `update`'s keep-better gate resample whole channels for their 95%
  interval, not single videos: one channel's videos share their errors. On the README data
  two models differing only by seed came out "significantly" different per video (interval
  0.0008 to 0.0114) and not per channel (-0.0054 to 0.0186), so a retrained model could be
  kept or rejected on noise.
- A model whose meta.json has no `created_at` no longer crashes `monitor` (give `--since`)
  or `update`, which now retrains it without the keep-better gate (which needs that time).
- Backtest folds split by videos, as documented, not by snapshot rows: on the README data
  "the first 50% of videos" was 57% of them, and test folds held 416 to 203 videos. Each
  fold also reports `mae_log_newest` (each test video once, its newest snapshot), the error
  to read for drift: the all-snapshot one moves with how often each fold's videos were
  refreshed. Re-measured on the README data: blend 0.556 ± 0.040 over 4 folds (was 0.543 ±
  0.041 with the row-based folds), still ahead of the network alone in every fold.
- The monitor's 1.25x alarm was measured and kept: a healthy model trips it 5% of the time
  at the 30-video minimum (whether new videos come one by one or channel by channel), under
  1% from 60 videos.
- The backtest's training on snapshots fetched after a fold's test window was measured:
  training only on those fetched by its end (half the rows) moved the blend from 0.556 to
  0.559 and the network from 0.569 to 0.571 on the README data. Kept, with the size documented.
- R² is undefined (NaN), not `1 - SSE`, for a constant target; Spearman no longer needs
  scipy 1.10 (it comes unpinned through scikit-learn, so an older one crashed at the end of a
  training run). The factor metrics are documented as ratios of count + 1.
- A tuned config records how many videos it was tuned on, and the saved model keeps that
  record. `train` and `update` warn when a channel or random split would now draw a
  different partition (more data reshuffles it, so rows the tuning scored on can land in the
  test set). A time split's test set stays the newest videos, so growth isn't flagged there.
- The README backtest was re-run with untuned defaults, since the tuning chose its settings on
  some of the backtest's test videos: blend 0.559 and network 0.569 (0.556 / 0.569 tuned), so
  tuning hardly flatters it. Two other review points are recorded in `tune.py` with what was
  measured.
- Training reports say what their numbers count and use the model's own settings:
  - Test figures are over snapshots (a video fetched several times counts once per fetch),
    and report.md, the HTML report and its scatter caption now say so instead of "videos".
  - report.md and report.png take the range label and its target coverage from the model's
    quantiles (they always said p10-p90 and 80%), and name its target (likes, comments)
    instead of views.
  - An undefined R² or rank correlation shows as "–", not "nan".
  - A NaN prediction no longer crashes the HTML report's scatter chart; such points are left
    out.
- Explanations no longer give a video without a thumbnail a "thumbnail" effect: the average
  video they compare with had the thumbnail's missing flag at 0 ("has one"). Their factors are
  documented as ratios of count + 1, which matters only for small counts.
- The model card, HTML report and dataset summary give the median per video (its newest
  snapshot), not per snapshot, and a likes or comments model's card gives that target's
  median rather than views'.
- Title, thumbnail and grid comparisons score every version at one moment: an undated video
  was scored at each version's own "now", so a minute or hour boundary could rank versions
  by timing. Equal predictions keep the order given, the draft first.
- Title suggestions: drafts that are only filler ("(Official Video)", "Ep. 5") get none;
  ".NET" keeps its dot; hashtags and emoji stay at the end; "Top 10 ...", "10 Tips ..." and
  "Day 3 of ..." aren't wrapped as topics; only the part before a separator is; an all-caps
  "THE" is kept; a draft in another language gets no English templates, and Claude is told
  the language. The Claude call times out after a minute with one retry, and the `llm` extra
  needs anthropic 2.25 or later (the first checked to accept the options it sends).
- Plans score every version of an undated draft at one moment, so versions are no longer
  ranked by which side of a minute or hour they were scored on.
- Plans pick the title and thumbnail as a pair (the top five titles with every thumbnail),
  since they interact in the network, rather than the best thumbnail for the title that was
  best with the draft's thumbnail.
- A recorded plan stores the gap since the last upload as it will be at the recommended
  publish time, and its prediction for that, which is what reviews compare with.
- A plan's JSON (`/plan`, `ytviews plan --json`) has no NaN: a missing skip cost or a 0/0
  ratio is null rather than an API error.
- `ytviews schedule` scores each day with the gap since the last upload as it will be that
  day (it used the first day's for all of them), and assigns days for the most total views,
  as its help says and as `calendar` does, rather than the most total log-views.
- `calendar` with no day far enough after the last upload says so, instead of a KeyError.
- A plan reads a draft's naive publish time as local to the plan's time zone, as the other
  planners do, and its publish-time grid starts from the same moment as its predictions.
- The competitor table says when each channel was last measured, how many days since its
  last upload (a pace says nothing about a channel that has gone quiet) and how old its
  videos were when their views were counted, since raw counts from channels collected at
  different times aren't side by side ("vs model" already allows for age).
- The digest keeps a channel snapshot taken in the same collection run as its videos (up to
  an hour after them); it was dropped as "after the period", blanking the subscriber line.
- `refresh` no longer spends every run's quota first on videos the API stopped returning
  (deleted, private, views hidden): they are sorted by when they were last asked for, so
  the next run carries on with the live videos behind them.
- One collection run stores one snapshot per video: a video on several trending charts, or a
  refresh straight after a collect, added near-identical snapshots minutes apart that
  weighted it several times in training. Snapshots within 10 minutes of one already stored
  are skipped (existing databases are unchanged; the README's data has none).
- `collect` stores channel stats 50 at a time as they arrive, so running out of quota keeps
  the batches already paid for.
- Durations given in weeks (streams over a week, "P1W2DT3H") are read; they were blank.
- The local quota budget counts timed-out and reset requests, which YouTube may have charged,
  so it stops before the real quota rather than after.
- A channel search that fails part-way on a server or network error keeps the channels from
  the pages already paid for, as it did when quota ran out.
- Thumbnails: a decoder error (SyntaxError, EOFError) makes an image unreadable rather than
  stopping a training run; a failed read is tried again instead of being remembered for the
  rest of the process; a download that isn't an image (an empty body, a proxy's page) isn't
  saved, so the next run fetches it again.
- `predict`, `explain` and `track` refuse non-finite or negative numbers (`--days inf`,
  `--duration -1`, `--hours nan`, `--views -5`, an `inf` in `--recent-views`) with a usage
  message, instead of a traceback or a NaN forecast; `predict --json` is strict JSON (NaN
  as null), and `explain` draws no bar for an effect it couldn't compute and `=` for none.
- An explanation's average video and prediction are never a negative count ("-0 likes").
- The app pins one "now" per hour in its cache key, so cached results don't outlive the
  hour they were for and every tab is for the same publish time; it shows the forecast's
  notes; it shows a dash instead of "nan%", "infx" or "infB"; an effect of 0 is "no
  effect"; and the subscribers field says 0 means "not given" (a typical channel).
- The API refuses a request body over about 17 MB with 413 before reading and parsing it,
  and before the API key is checked: field limits only applied once a body was in memory.
- Every API response writes NaN and infinity as null itself, rather than relying on the
  installed FastAPI version to do so.
- A live forecast (`track`, `/track`) never expects a negative number of views so far.
- `published_at` in the API is documented as read in UTC when given without an offset.
- On Windows, which has no system time zone database, `tzdata` is installed, so time zones
  (even UTC) work.
- Thumbnail text (OCR): a decoder error makes an image unreadable rather than stopping a
  training run; each file is read once per batch (an API request on an OCR model ran OCR
  168 times on one thumbnail for its publish-time grid, about 80 s); and a failure inside an
  API request isn't remembered for the life of the server.
- Retraining a model trained with `--text-encoder auto` asks for `auto` again: a model that
  fell back to TF-IDF once (sentence-transformers unreachable) was pinned to TF-IDF.
- Below the youngest training age, the blend's extension of LightGBM by the network's
  growth is never positive, so a younger video never gets more views. With the growth head
  (the default) it already wasn't; without it, the network isn't monotone in age.
- With `--split channel`, each network member's early-stopping and range-calibration rows
  are whole held-out channels, as the evaluation's are, rather than random videos from
  channels the member trained on. (Time splits, the default and the README's, are as before.)
- Uploads published together (the same time, or a CSV with dates but no times) are no longer
  each other's channel history or "days since the last upload" (0) in training. At
  prediction an upload within an hour is the video itself, so training now matches. (The
  README data has no such pairs: its features are unchanged.)
- Model comparisons (`compare-models`, the `update` gate) give no interval over fewer than 5
  channels, and say "too few channels" rather than a verdict. With one channel (or missing
  and empty channel ids, which count as one) the interval was a single point or came from
  resampling videos, which is too narrow: a candidate a hair worse was rejected as "clearly
  worse". The gate, which replaces the model unless the candidate is clearly worse, now
  promotes in that case.
- The `update` gate notes when the candidate was trained with a random or channel split:
  its held-out videos aren't its newest, so the comparison isn't like for like.
- `tune --split channel`: trials hold out whole channels for early stopping, as training does,
  so the chosen config is picked under the setup it's trained in.
- A tuned config records where a time split's test set starts. `train --config` and `update`
  warn when it now starts earlier: older videos collected since (a new channel's back
  catalogue) would put rows the tuning scored on into the test set.
- An ONNX export records the network it was made from. The ONNX backend refuses an export
  left behind when a retrained model is copied over (it served the old network with the new
  features and blend). `ytviews update` exports a retrained model again when the one it
  replaced had an export; before, a server on `YTVIEWS_BACKEND=onnx` kept the old model.
- `export-onnx` on PyTorch older than 2.5 says it needs 2.5, instead of a TypeError.
- `Predictor.predict([])` returns `[]` (was KeyError).
- README: a model folder is loaded with pickle; only load folders you trust.
- Drift monitor (`ytviews monitor`, and the retrain trigger in `update`):
  - videos from channels first collected after training aren't scored (counted apart): a
    new population, not drift, which raised "degraded" after adding competitors;
  - a reference from a random or channel split gives "unclear" (not like for like) rather
    than a retrain;
  - new models record how many videos the reference came from; fewer than 30 isn't judged by;
  - a NaN among too few new videos says "too few", not "degraded"; a NaN reference says so.
- `update` remembers a retrain the keep-better gate kept out, and doesn't retrain for the same
  alarm until 30 more new videos arrive (it retrained, and threw the result away, every run).
  Checked and not changed: video age, since held-out error doesn't grow for young videos on
  the README data (0.31–0.44 under a week, 0.50 overall).
- Channel report (`channel-report`, and the one `update` writes):
  - a NULL title, or a channel whose videos have no category, no longer crashes it;
  - missing predictions show "–" (were "nan", and a "nan×" ratio styled as a miss);
  - `--channel-id ""` reports the channel-less videos, not every channel in the store;
  - an upload within an hour of another isn't its history or "last upload" (as in training);
  - publish dates are in the report's time zone, like its publish times;
  - a given `now` sets the publish-time slots and the page's date (they used the real date).
- Video CSVs (`batch`, `schedule`, `calendar`):
  - every cell is read as text, so a video titled "NA" or "None" is a title (was "row 2 has
    no title") and ids keep leading zeros;
  - a number as `published_at` is an error (was read as nanoseconds: 1 January 1970);
  - yes/no columns accept 1/0, true/false, yes/no, on/off (and hd/sd for `hd`), and anything
    else is an error (was False: the API's own "hd" read as SD);
  - numbers are checked as the API checks them: finite, not negative, `age_days` above 0;
  - a relative `thumbnail_path` is relative to the CSV's folder, and one that isn't found is
    an error (it was predicted as if there were no thumbnail);
  - `schedule` and `calendar` say a file isn't a UTF-8 CSV rather than a traceback.
- Title terms (channel report, digest) skip a video with no title rather than crashing.
- Stores made by older versions: timestamps saved with an offset, a "Z" or no zone are
  rewritten in UTC once on opening (latest snapshots are picked by comparing the text, so a
  `+05:00` snapshot could beat a later one). An unreadable stored time no longer becomes a
  video's "latest" snapshot and drops it. Channel fetch times are now saved in UTC too.
- `import-legacy` also leaves out a snapshot with more views than one fetched after it (a
  misdated file showed views falling over time).
- A channel that has hidden its subscriber count is no longer given an estimate from its old
  visible snapshots: the count stays unknown, as the model's missing flag expects.
- README: past live streams and premieres are collected as ordinary uploads (a limitation).
- Thumbnails are read as they look: upright (EXIF orientation), 16-bit and float images
  scaled to 8 bits (they came out pure white or black), transparency flattened on white (it
  was black), and images under 8 pixels a side counted as missing. YouTube's stored "high"
  thumbnail is a 4:3 frame with black bars around a 16:9 picture; the bars are cropped, so
  training thumbnails read like the 16:9 draft a creator uploads. The API's uploads go
  through the same step. Models trained before keep the old reading (the encoder records
  its decode version) and their embedding caches stay valid.
- CLIP decodes and encodes thumbnails 64 at a time (a cold cache held every image decoded at
  once), and an image the model rejects is counted as missing instead of stopping the run.
- Thumbnail text (OCR) reads the same picture as the other thumbnail features: upright, on
  white, with YouTube's letterbox bars cropped, so a text box's area is a share of the
  picture rather than of the frame. Models saved before keep their old reading, and old
  cached readings stay theirs.
- The letterbox crop is applied only to YouTube's 4:3 frame sizes and only where the bars
  have an edge: a dark 4:3 picture (night sky and ground) is no longer cropped.
- API uploads keep transparency, bit depth and the orientation tag, so each model reads them
  as it was trained to (round 128's step had changed them for every model).
- `ytviews thumbnails`: a download cut short is no longer saved (it was then skipped by every
  later run), an empty or non-image file left by an older version is fetched again, and a
  local write failure (disk full) is logged as such instead of being counted as the server
  being unreachable and stopping the batch.
- README: a thumbnail replaced on YouTube is not downloaded again (a limitation).
- Early-views forecast (`track`): snapshots under an hour after publishing (or before it)
  are no longer calibration pairs, as `track` refuses views that young. The later surprise
  is measured against the model's view of the early snapshot at the later age, as `track`
  forecasts, not against the later row's own channel statistics (measured on the README data:
  held-out log error 0.1095 → 0.1092, coverage 0.795 → 0.792, a consistency fix). The age
  term is held to the early ages the fit saw (a 60-day-old video's lead could come out
  doubled), the range always contains the median, and views older than the video
  (`published_at` plus their age in the future) are refused.
- Publish times: the grid starts at the next whole hour, so the rest of today is a candidate
  (it started at the next midnight, and a "Monday 14:00" shown on a Monday meant next week).
  `ytviews when` prints each slot's date and its prediction as published (the ranking holds
  the gap since the last upload fixed, so its numbers weren't quite `predict`'s), and says
  when every hour is within 5% or the spread is well inside the model's range for one video.
- `schedule`: a `days_since_last_upload` given in the CSV now grows with the wait for each
  later day, as the docstring promised (every day was scored with the same gap).
- `plan`: a draft dated weeks ahead has its publish time chosen in its own week, not moved to
  the coming one under the gap of the original date.
- Title suggestions: Claude's and your own extra titles are held to YouTube's limits (100
  characters, no "<" or ">"), as the rewrites were; near-copies (spacing, Unicode form, a
  trailing "!" or ".") are ranked once, so a cosmetic change is never "the best title".
  Rewrites: a draft in another script gets no English templates when no language is given;
  "—", "•", "·" and " / " separate parts like "|" and "-"; hashtags are kept as tags, not used
  as the topic; a Spanish "¡...!" keeps its closing "!"; only episode markers between parts or
  at the end, and brackets holding known filler ("(Official Video)", "[4K]"), are removed, so
  "Dune Part 2" and "(Vegan)" stay. An anthropic package older than the `[llm]` pin logs how
  to upgrade and falls back to the rewrites instead of failing `plan --llm` and `/plan`.
- Explanations: a feature group the video gave no input for (no subscriber or channel
  counts, no upload history, no duration, no language, no description) is shown as "not
  given" instead of an effect measured against the average (the README example showed
  `channel history x1.59` for a command that gave no history). With an OCR thumbnail
  encoder, the thumbnail-title word overlap is its own group counted as a title change, so a
  plan that only changes the title no longer credits part of the gain to the thumbnail. The
  reference line reads "a video with average inputs", which is what it is (not the average
  prediction over real videos). README example updated from a fresh demo model.
- `update`'s keep-better gate: with too few channels for an interval (a creator collecting
  only their own channel), it decides on the point estimate, keeping the current model when
  the candidate's error is more than 5% higher (a candidate twice as bad was promoted,
  since a missing interval read as "not clearly worse"). A candidate trained with a random
  or channel split is not judged by a comparison that isn't like for like (a channel split's
  was always declined, so the model never refreshed); the note now says what is wrong for
  each split. A few videos the current model can't score are left out of the comparison,
  instead of making its error NaN and promoting the candidate untested.
- Web app: uploaded thumbnails are checked as the API checks them (JPEG, PNG or WebP only, at
  most 2 MB and 4096x4096, decoded in full; the checks now live in `images.clean_upload`,
  shared by both), and saved once per upload as a clean PNG in a private per-session folder
  instead of world-readable files in the system temp folder rewritten on every rerun. Drafts
  stay out of the on-disk caches (embeddings, OCR) and image statistics, as API requests do.
  With `YTVIEWS_MODEL` set the model folder can't be changed from the page (loading a model
  runs code from its files); `YTVIEWS_ALLOW_MODEL_PATH=1` allows it. The early-views forecast
  counts the publish time from now to the minute, as the CLI does (it used the hour, rounded
  down, which could move the publish hour and the pace); hours are capped at 100 years, and
  a forecast that fails shows an error instead of a traceback. The explanation says "average
  inputs" and shows inputs left blank as "not given", as the CLI does.
- Drift monitor: new videos whose prediction isn't a number are left out of the live error
  and counted (one of them made it NaN, a "degraded" alarm that no retrain could clear);
  more than 10% of them is still an alarm. A premiere first fetched before training and
  published after it is no longer scored as a video the model couldn't have seen. In
  `update`, a reference measured on too few test videos leads to a retrain once 30 new
  videos exist (it could never clear by waiting, so such a model was never retrained); a
  model trained with a random or channel split gets a note that `--retrain auto` never
  retrains it; and a declined `--retrain always` no longer records a decline that silenced
  the next real alarm for 30 videos.
- Measured the drift alarm's remaining review points on the README data (267 held-out
  videos, 74 channels; numbers in `monitor.py`) and kept the rule: young videos have smaller
  errors, not larger (the 30 youngest 0.87x the reference), so no age matching is needed;
  checking after every new video raises the false-alarm rate from 4.1% to 7.9%; a live
  sample from 1-5 channels alarms 13-17% of the time. A channel-resampled bound cut those
  false alarms but missed real degradations more often, while a false alarm only costs a
  retrain that the keep-better gate judges.
- Reports (HTML, report.md, MODEL_CARD.md): a metric that isn't a number shows "–" instead
  of "nan×", "nan%" or "nan higher than the best baseline" (the HTML table's bars were
  `width:nanpx`). A blend that gave the network 0% is described as a LightGBM model, and the
  importance section is "What the model relies on" (it always measured the shipped blend).
  The held-out share is what was counted ("54 of 265 videos held out"; `held_out` in
  meta.json) instead of `test_size` called "of videos" for every split. When the scored
  model used other encoders than the saved refit (`evaluated_with`), the reports say so. An
  earlier run's report files in the same folder are removed before the new model is saved,
  so a stopped run or a missing matplotlib can't leave another model's plot next to it.
- Tests: the live-forecast property test now expects the round-130 refusal of views older
  than the video; which examples hit it depends on today's date, and from 2027 some did.
- Checked for other dates that break as time passes: no source file hard-codes a year, and
  the whole suite passes with the clock moved to mid-2028 and to 2031, apart from the API's
  two reload tests, which compare file timestamps (not moved) with the clock.
  `scripts/clockshift.py` and a CONTRIBUTING section show how to repeat the check.
- Tuning: videos without a channel id no longer crash a channel split's trials (their
  early-stopping groups now use `evaluate.split_groups`, shared with training). Tuning is
  refused up front with fewer than 10 inner-validation videos (configs were ranked on 2 or 3
  rows) or, for a channel split, fewer than two channels to train on (an unclear sklearn
  error). A trial that diverges is recorded as failed and the search goes on (one used to
  lose the whole search). `--out` in a missing folder is created instead of failing after
  the last trial. The tuned config records the encoders it was tuned with and how many test
  videos share the time split's cutoff: `train` and `update` now warn when the encoders
  differ, or when the same cutoff puts more tied videos, ones tuning scored on, in the test.
- YouTube API client: the API key is removed from errors before anything logs, prints or
  chains them (an HttpError's text is its request URL, `key=...` included: it reached the
  log for every skipped channel and `doctor`'s output). Paging stops when a page hands back
  a token it already used (an empty page repeating its token spent the whole budget). A
  request that never left the machine (no DNS, refused, TLS) costs no quota, and an offline
  run raises the network error instead of "raise --quota-budget". Back-off waits out the
  server's `Retry-After` (up to 2 minutes) with jitter; a rate limit that outlasts it stops
  `collect` instead of skipping every following channel as if it were deleted.
- HTTP API (security review): every route but `/plan` now takes a body of at most one
  thumbnail plus text (3.7 MB; `/plan` keeps 17.8 MB), and a request without the right
  `X-API-Key` is refused before its body is read (a body of junk under the one shared limit
  was read and parsed on the event loop by anyone). A chunked body over the limit gets 413,
  not 400. `YTVIEWS_ALLOW_LLM` is ignored (with a warning) without `YTVIEWS_API_KEY`, and at
  most two Claude calls run at once (more get 503). Validation errors no longer echo their
  input (a 17 MB field came back whole). `/track` returns 422 only for the caller's own
  mistakes (`TrackInputError`), not any ValueError from deeper down. Uploads to a model
  without thumbnails aren't decoded, and a cleaned upload over 16 MB is refused. A key with
  non-ASCII characters matches. The shared sentence-transformer models (text and CLIP) are
  used by one thread at a time (their tokenizers raise "Already borrowed" otherwise).
  `ytviews serve` warns when it listens beyond localhost with no API key.
- ONNX backend (review): `ytviews update` judges the current model with PyTorch whatever
  `YTVIEWS_BACKEND` says; on ONNX a model with no export, or a stale one, read as "no model",
  so every run retrained and replaced it without the keep-better gate. Without PyTorch, a
  model whose encoders need it (sentence-transformers, CLIP) is refused when it loads instead
  of failing every prediction. `export-onnx` removes an export whose predictions differ from
  PyTorch's by more than 1e-3 (it printed the difference and succeeded), and checks a single
  row and a very young video too. `network.json` records the sha1 of the graph and its
  weights, so another model's graph beside it is refused, and an export without the stamps
  warns. An export is written beside the model and moved in, so one stopped half way leaves
  the old one whole. onnxruntime uses at most 4 threads per prediction (the CPUs the process
  may use; `YTVIEWS_ONNX_THREADS`), not one per host core for every concurrent request.
- SQLite store (review): databases use WAL and a 60 s busy timeout, so a read in progress
  (an export, the app) no longer makes a collection job's commit fail with "database is
  locked", losing a batch it had paid quota for. Opening an older database while another
  process holds the lock no longer fails a read: each migration step that writes waits for a
  later open. Snapshot times written with a space (`2024-01-01 12:00:00+00:00`) are
  normalised too (they sorted before same-day ISO times, so an older snapshot was taken as the
  latest), and once every time is normalised `PRAGMA user_version` says so and later opens
  skip the full-table scan. An unreadable snapshot time no longer makes a video look freshest
  to `refresh`, and no longer stops `import-legacy`. A video made private and public again
  keeps its first publish date (the new one put every earlier snapshot before publishing,
  as months of views at a few hours old). `subscribers_at_publish` finds each channel's rows
  once (2.4x faster at 3,000 channels, same output; the old scan per channel grew with
  channels x rows). `export --features` computes channel history from every snapshot, as
  training does, then keeps the latest of each video. The README data loads identically.
  Not changed: collapsing same-run duplicate snapshots already stored by older versions
  (that deletes rows on open) and loading video text once per video instead of per snapshot.
- Channel features (review): an upload within an hour of the video (the same time, or
  date-only imports at midnight) was already left out of its history, but not out of its
  channel average and video count: a twin's views after publishing became a feature (a 10-view
  video got a 500,050 average from its 1M-view twin), unlike at prediction. Both now treat
  twins as not there yet. An upload with no readable snapshot time no longer crashes
  `add_channel_history`. A video already out, given recent-upload views without their ages,
  gets no history instead of one that may hold its own views. Rows are grouped by channel
  once, and the later-uploads pass runs once instead of twice (0.89 s vs 1.17 s on the README
  data). The README data has no twins, and its features are identical. Not changed: an
  earlier upload with no snapshot from before the video still counts at its earliest one
  (with one snapshot per video, the alternative leaves almost no history).
- Network training (review): `NeuralRegressor.fit(augmented=...)` needs groups tying each
  copy to its original (without them a copy could train while its original validated,
  narrowing the intervals; both callers already pass them), and a validation split with no
  real rows is a clear error, not "never reached a finite validation loss". Fewer than two
  videos (or channels, on a channel split) is a clear error instead of sklearn's "train set
  will be empty", which `tune` logged as a diverged trial. A constant float32 target is no
  longer scaled by its rounding noise (a std of 1.9e-6 made the standardised target noise at
  +-1 and the launch term ~1e6 larger). A loaded regressor keeps its age stats (a refit
  rebuilt the launch term from nothing) and its own copy of the model settings. Training on
  ordinary data is unchanged, so the README figures stand.
- Blend (review): a blended model returns an empty result for an empty batch (LightGBM
  raised "Found array with 0 sample(s)"; the network alone returned an empty array). One
  non-finite inner-validation row no longer makes the blend's range floor and stretch NaN,
  and with them every range the saved model serves, nor makes the weight search fall back to
  LightGBM alone (every error NaN, so `min` took the first weight): such rows are left out,
  with a note. Measured and not changed: taking LightGBM at the age floor for younger videos
  (the reviewer's point that its trees can already drop below the floor, so the network's
  growth counts part of the drop twice). Same data and config, two seeds: test MAE
  0.525/0.522 -> 0.529/0.529, worse.
- README results reproduce: `ytviews synth --now TIME` dates the synthetic data relative to
  a fixed time instead of the clock. The table no longer reproduced (blend MAE 0.529 and
  coverage 75-77% when re-run on 1 January 2027, against 0.494 and 88% listed). Investigated:
  no code regression. On the December data regenerated with the clock set back, the commit
  that measured the table and the current code give the same 0.497 and 87%. Generated two
  days later, the same seed gives other weekdays and hours of day for the uploads, which
  alone moves the blend to 0.518 and 80% on the same config (the re-tuned config then did a
  little worse again: tuning noise). The table is re-measured with the current code on
  `--now 2026-12-30T09:45:00Z` (tuned, two seeds): blend 0.497/0.502, coverage 87%/87%, by
  group 82-91%; the backtest 0.555 for the blend (0.556 listed before).
- Blend range under shifted data, measured (no change): the range is calibrated on the newest
  training videos, as the test set is, and covers 87-88% on the README data but 75-78% on
  the same generator dated two days later, where those videos happen to be easier than the
  test ones. Never letting the blend's range be narrower than the network's own (stretch at
  least 1 on each side) brings that to 85%, but the ranges are 6-22% wider and the 80%
  interval score (width plus 10x each miss) is worse on all four runs (two dates, two
  seeds), so the calibration stays as it is. Check the coverage in each training report.
- Early-views forecast (`track`) review fixes:
  - Observed views that are not a count (NaN, infinite, negative) are refused; they gave a
    forecast of NaNs, or a negative pace, marked calibrated.
  - A `published_at` within 5 minutes of now with views is refused: it passed the one-hour
    check and was scored as a planned upload (one more on the channel, no wait).
  - An uncalibrated model's range is ramped in from its narrowest, as the calibrated ranges
    are: an hour ahead it gave the model's whole range for a new video (about 5x).
  - Forecasts past the training ages now say they extrapolate; only the observed age was
    checked.
  - Live uploads, the digest and `track --video-id` read stored videos by their snapshot's
    clock: a store dated ahead of this machine (synth --now, a clock running fast) raised
    an error for every upload and stopped the report.
  - Measured, no change: the calibrated range covers 79.5% of the README data's 244 held-out
    pairs in-sample and 77.9% out of fold (5 folds), too small a gap to refit for.
- Channel report review fixes:
  - "Biggest wins" holds only uploads above expectation and "Biggest misses" only those
    below; the factor-sorted table was split in half, so a channel whose uploads all fell
    short listed misses as wins. A side with none says so.
  - A naive `now` is UTC for the whole report; the publish-time grid read it in the
    report's time zone, hours off the moment the rest describes.
  - "Still growing" leaves out uploads not yet out at `now`.
  - Not changed: `pulse` scores live uploads with the channel's subscriber count today (the
    API gives no history; a month's growth is small next to the range), and the digest's
    re-estimate of subscribers keys on the snapshots video rows carry (a refresh stopped
    between channels and videos is the only case that differs).
- Drift monitor and `update` review fixes:
  - Unscorable new videos only call the model degraded from 30 new videos on: one odd
    video among the first three was "degraded; retrain", and the keep-better gate then
    promoted the retrain on too few videos to compare.
  - A declined retrain records every new video, scored or not: with a model scoring none,
    it recorded 0 and "waiting for 30 more new videos" never cleared.
  - `update` puts back a model a swap stopped half way retiring (killed between the two
    renames); it retrained with default settings and no keep-better check, leaving the
    old model hidden.
  - Not changed (recorded for a measurement round): the gate scores the candidate's
    train-split model, not its refit; the reference includes test videos from channels the
    split's training rows lacked, which live scoring leaves out; models saved before
    `monitor_reference` compare with an all-snapshot error.
- Measured the three monitor and gate questions on the README store replayed in time (a
  model trained on it as of 16 Dec, a candidate as of 23 Dec, scored on later uploads):
  - The gate's candidate is its train-split model, trained on less data: the gate
    promoted (0.526 vs 0.534 on 57 shared videos), and the two refits were level on the 49
    uploads neither saw (0.432 vs 0.417). No change.
  - The reference's channels: every test video's channel was in the training rows (267 of
    267), so there was nothing to exclude here. No change.
  - The saved refit's live error was 0.72-0.78x its reference (0.534 and 0.490 against
    0.680), so a degradation must reach about 1.6-1.7x before the 1.25x alarm. Recorded
    in `monitor.py`; one replay and one seed are not enough to change the threshold.
- The drift reference, replayed at five dates (5-19 Dec) with two seeds each: the saved
  model's live error stayed 0.49-0.53 while its reference ranged 0.49-0.68, so the live
  ratio ran 0.72-1.05. False alarms at 1.25x stayed 0-5%; a real 1.5x degradation was
  caught 9-98% of the time, depending on the date. The spread comes from the reference,
  which mixes test videos at refreshed and at weeks-stale snapshots (0.62 vs 0.83 on
  16 Dec), not from a fixed refit bias, so scaling it would not help. No change; recorded
  in `monitor.py`. A scheduled retrain covers what the alarm misses.
- An age-matched drift reference (the test error per age bucket, weighted by the live
  videos' ages), measured on the same ten replayed models: the ratio's spread barely
  narrowed (0.75-1.05, standard deviation 0.099 vs 0.111) and a 1.5x degradation was caught
  50% of the time on average vs 47%. Not worth the change; recorded in `monitor.py`.
- HTTP API review fixes:
  - A `published_at` without a UTC offset is UTC on every endpoint; `/plan` read it in the
    request's `timezone`, scoring another hour than `/predict` for the same video.
  - Tags are read as the CLI reads them: stripped, empty ones dropped, and a `|` splits a
    tag (the features store tags joined by `|`, so it counted as two).
  - Base64 with line breaks (as `base64` and `encodebytes` wrap it) is accepted.
  - New model files that failed to load are tried again after a minute; a passing failure
    (memory with two models loaded, too many open files) kept the old model until the files
    changed again.
- Web app review fixes:
  - It keeps serving the model that loaded while new files are being written, as the API
    does: a rerun mid-save loaded a mix of old and new files, or found no model at all.
  - On a shared server (`YTVIEWS_MODEL` set) load errors say nothing about the server's
    paths or libraries, and an incompatible save is reported as needing a retrain. The
    early-views forecast shows only its own input errors, and no longer blanks the tabs
    after it.
  - On a shared server each visitor's drafts are their own (`YTVIEWS_SHARED_DRAFTS=1` for
    one shared file); every visitor could list, load and delete everyone's.
  - On a shared server Claude suggestions need `YTVIEWS_APP_ALLOW_LLM=1` as well as
    `YTVIEWS_ALLOW_LLM`, since the app has no access control, and at most two run at once.
- Collection review fixes:
  - `collect` stores each channel's videos a call's worth at a time: quota running out on a
    channel's third call lost the two already paid for, and the next run paid again.
  - `refresh` moves a batch the API refuses (a malformed stored id, a server error that
    outlasted the retries) to the back and carries on; every later run started with it and
    stopped there. A network failure, a rate limit or the quota still stops the run.
  - Trending charts stop on a rate limit that outlasted the back-off instead of skipping
    every next region as if it had no chart, behind a normal "Stored" message.
  - The scheduled collection job saves the dataset after a collect or refresh that stopped
    part-way (not after a failed restore), so a day's snapshots aren't lost with the runner.
- Planner review fixes:
  - A draft dated later today is no longer told to publish at an hour already gone: the
    slot grid started at midnight of its day.
  - The calendar grows a gap since the last upload given outright with the wait, as
    `schedule` does; the first video scored the same gap on every day, so waiting cost
    nothing.
  - `schedule` reads a naive start as local time in its time zone throughout; the gaps and
    "now" read it as UTC, hours off the slot grid.
  - When only the thumbnail changed, the thumbnail-text-vs-title effect is credited to the
    thumbnail, not to a title left as it was.
- The plan's thumbnail and publish-slot tables are ranked for the version it recommends:
  when the search keeps the draft's title or thumbnail, they were ranked with the top
  title-and-thumbnail pair, beside a "draft is already the best" headline. (A slot picked
  for that pair stays the recommended slot; the table may then rank another hour first.)
- Competitor comparison and report review fixes:
  - "Days since last upload" counts from when the channel's uploads were last listed: a
    refresh of its stats alone made an active channel look quiet.
  - No "uploads per week" from under a week of uploads (two a few hours apart read as 56 a
    week, and could become a style hint).
  - Channels the model was trained on score near 1.00x: one is no longer taken as a leader
    against yours when yours is out-of-sample (or the other way round); the hints say
    which channels were left out.
  - Channel names and hints are plain text in the Markdown output (HTML and table syntax
    escaped).
  - The report's model table sorts a model with no error last instead of unordering the
    rest; an older likes or comments model's median is labelled as views, as it is.
  - `outliers` checks every listed video, not each channel's newest 30, for the in-sample
    note.
  - Not changed: each channel's gap is as of when it was measured (shown in the table);
    counting to today would claim no uploads since for a channel not collected since.
- Digest and drafts review fixes:
  - Views gained and the subscriber change are measured from the period's start,
    between the snapshots either side of it: the snapshot before alone could be most of
    a period older, and that period's growth was counted again.
  - A video published just before the period and first measured in it counts its views
    from publish; it was counted in no period at all.
  - Subscribers at publish are always re-estimated from channel snapshots up to the
    period's end: a stats-only refresh after it, carried by no video row, leaked in.
  - The header's dates are in the digest's time zone (as its slots are), with the start's
    year when the period spans New Year.
  - A period with no snapshots of the channel says so instead of "Nothing published".
  - Drafts: saves and deletes also take a file lock beside the drafts file, so two app
    processes sharing it don't lose each other's saves (thread lock alone on Windows).
- ONNX, cache and image review fixes:
  - Every ONNX export is compared with PyTorch and removed if they differ, including the
    re-export after `update` retrains (only `export-onnx` checked before); a model that
    uses thumbnails is probed with one too.
  - An embedding-cache row that isn't whole float32s (a torn write) is a miss, encoded
    again, instead of an error that stopped training or prediction.
  - Any error decoding a thumbnail (a malformed EXIF block raises struct.error or
    IndexError) counts as an unreadable image, not a stopped training run.
  - Face detection scales an image by its longer side: a 256 x 65536 upload was scanned
    at full size.
  - Not changed: cached embeddings are keyed by the encoder's name, so a local encoder
    folder retrained in place reuses old vectors; use a new folder name, or clear the
    cache
    (`$YTVIEWS_CACHE_DIR`, default `~/.cache/ytviews`).
- Tuning, backtest and benchmark review: a backtest fold is skipped when its test window
  holds fewer than 10 videos, not 10 rows. A few videos refreshed many times passed, and
  their error counted in the across-fold summary as much as a fold of hundreds. Tuning and
  the benchmark had no findings.
- Store review fixes:
  - A legacy import never overwrites a stored snapshot of the same time: files imported
    with one `--fetched-at` (or sharing a checkout's modification time) replaced each
    other's snapshots, and a richer API snapshot's likes and comments.
  - A real fetch within minutes of a legacy snapshot replaces it: a legacy file is stamped
    with its file's time, often "now" after a copy, and its old count stayed the latest.
  - A read-only database made before some tables existed opens (those tables are empty
    temporary ones); it raised "attempt to write a readonly database".
  - A WAL database that can't be opened as it is (a read-only mount with no `-shm` file
    beside it) is opened read-only and unchanging instead of failing.
- Features and text review fixes:
  - A planned video's channel history and gap leave out an upload from the hour before
    it, as training does (an upload that close is its twin; training's gaps are never
    under an hour). A video planned right after an upload was given a gap and history no
    training row has.
  - The fine-tuned title encoder (`sbert-ft`) encodes, and rebuilds after loading, under
    the shared encoder lock: two API requests at once could fail with "Already borrowed".
  - Not changed yet, as it changes the model's inputs and needs measuring first: the
    fine-tuned title encoder is tuned on the same rows the network then trains on.
- The description text keeps the tags when a long description doesn't fit its 1000
  characters: the description is cut instead (tags up to 300 characters). Cutting the
  joined text dropped every tag of a video with a long description. Text that fits is
  exactly as before; the synthetic README data always fits (checked: all 2,927 videos'
  text is identical), so its figures are unchanged. There is no real-data measurement of
  the effect.
- Explanation review fixes (what each input did to a prediction):
  - Tags alone count as giving the description text (it holds them), and uploads' ages
    alone as giving the channel history (they set the gap); both showed "not given" with
    their effect hidden in the baseline.
  - Without a duration, only the duration and Shorts columns are held at the video's
    value: caption and HD are always given and keep their effect under "format".
  - With subscribers but no history, the history the model imputes from subscribers
    counts under channel size. The "average inputs" baseline carried this channel's size,
    so a 1M- and a 1K-subscriber channel had different "average" videos.
- Network, blend and baselines review: one finding, recorded rather than changed. The
  launch curve reads the standardised age, clipped at 8 standard deviations, so with
  training ages bunched tightly enough a very young video would read as older. For a
  1-hour-old video that needs a log-age spread under 0.55; the README model's is 1.60.
  Passing the age unclipped would change saved and exported models' inputs, so the limit
  is noted in the code instead. The blend and the baselines had no findings.
- Training review fixes, for tiny datasets:
  - The blend weight and its range need 10 videos on each side of the inner split, not 10
    rows, and 2 inner groups. Ten snapshots of one video had set the weight and the
    stretch of every served range; a channel split with 2 training channels crashed while
    training the inner network. Both now use the network alone.
  - A member whose training split has fewer than 2 rows is an error. Every batch needs 2
    rows, so it had been saved untrained, with normal-looking metrics.
  - Recorded, not changed: with a time split, each member stops early and calibrates on
    random held-out videos, not the newest. On the README data the network alone still
    covers 86% of the newest test uploads (target 80%), so a time-ordered holdout is not
    needed there.
- API and app review fixes:
  - API: a first model load that failed for a passing reason (short of memory, a temporary
    I/O error) is tried again after a minute. It had answered 503 until a restart. /track
    keeps answering a 500 for an error from inside the model, as round 142 decided: a 422
    is for the caller's own mistakes.
  - Thumbnail tips turn a phone photo upright (its EXIF orientation) before editing it. The
    original was scored upright and every edit sideways.
  - App: the last good model is kept as loaded. Reloading it by key could read files that
    had changed since, and keep that mix as "good". New files that don't load are tried
    again after a minute, not on every rerun of every session.
  - App: when Claude is busy, the "Title ideas" tab shows a warning without ending the
    run, so "Best time" and "Model report" are no longer left blank.
  - App: the API's limits apply. 300-character titles, a 10,000-character description, 50
    candidate titles, 20 plan titles, 50 recent uploads and 5 thumbnails per uploader
    (with a warning for the rest). Uploads over 2 MB are refused by Streamlit itself
    (`.streamlit/config.toml`, copied into the Docker image), not held in memory first.
    Compared thumbnails are scored once, through the cache.
  - App: upload folders and drafts files of sessions quiet for 2 days are removed, at
    most hourly. Each visit had left its own behind.
  Every retrain that replaces a model trains beside it and swaps the folder in whole, so an
  interrupted run never leaves a mix of old and new files.

**Packaging**
- ONNX backend: `ytviews export-onnx` exports the network ensemble; `Predictor.load(...,
  backend="onnx")` / `YTVIEWS_BACKEND=onnx` predicts without importing PyTorch (about 10x
  faster per single prediction, same results to ~1e-6). `Dockerfile.serve` is a torch-free API
  image. The blend moved to `ytviews.blend` (still importable from `ytviews.train`).
- PyPI-ready as `ytviews`: SPDX license, classifiers and project URLs, the version read from
  `ytviews.__version__`, absolute README links (they render on PyPI), a CI job that builds and
  checks the distribution, and a tag-triggered release workflow with trusted publishing.
- A documentation site (MkDocs Material): README, generated CLI reference, Python API from
  docstrings, changelog; built strictly on every PR and published to GitHub Pages from main.

**Legacy**
- `legacy/` keeps v1 unchanged, plus a corrected copy (`projectFinal_fixed.py`, from PR #2):
  no validation on the test set, the right category search parameter, a separate numeric
  subscriber input, log1p targets, baselines and a split by channel. `README_fixed.md`
  describes the code accurately; the original docs claim a Transformer with GloVe embeddings.

## 1.0 (legacy)

The original course project: BiLSTM models over title, description, channel name and category
in a single script. See `legacy/README.md`.
