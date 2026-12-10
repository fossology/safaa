<!--
SPDX-FileCopyrightText: © 2026 Siemens AG
SPDX-FileContributor: Kaushlendra Pratap Singh <kaushlendra-pratap.singh@siemens.com>
SPDX-License-Identifier: LGPL-2.1-only
-->

# Training Pipeline Documentation

## Overview

Safaa has three models:

| Model | Job | Retrained by |
|---|---|---|
| False positive detector (TF-IDF + linear SGD) | Is this scanner finding a real copyright statement? | `train_and_release.py` (CI or local) |
| Declutter (rules; spaCy model kept for research) | Which part of the finding is the statement? | `datasets/declutter_benchmark.csv`, `retrain_declutter.py` |
| Entity recognizer (spaCy NER) | Where is the holder? Feeds the detector's preprocessing | `SafaaAgent.train_ner_model` |

The detector is **retrained from scratch** every time: the vocabulary is refitted,
so words the previous model never saw count. A candidate is released only if it
passes the non-regression gate on the fixed OSSelot holdout. The historical
holdout has already informed development; it is not an untouched independent
benchmark. Production certification also needs a separately curated fresh benchmark.

## The data

| File | What it is |
|---|---|
| `datasets/false_positive_detection_dataset.csv` | The 2023 dataset (`copyright`, `falsePositive`) |
| `datasets/false_positive_detection_corrections.csv` | Reviewed relabels and exclusions for it, applied at training time; the original stays untouched. A correction that no longer matches its row stops the run. |
| `datasets/osselot_dataset.csv` | Copyright agent findings on 233 [OSSelot](https://www.osselot.org) packages, labelled against what OSSelot's reviewers kept for each file (CC0-1.0) |
| `datasets/osselot_corrections.csv` | Reviewed OSSelot relabels/exclusions; not an ordinary training CSV |
| `datasets/regression_cases.csv` | Hand-verified cases no new model may newly fail |
| `datasets/training_manifest.json` | Versioned held-out package names and persistent extra training CSVs |

The manifest fixes package membership when the dataset grows. Changing its
holdout to packages the baseline could have trained on is refused.
Training excludes case/whitespace-normalized holdout and regression texts,
including copies from legacy data or extra CSVs, before pattern capping.

Labels are binary: `0` = real copyright, `1` = false positive. Statements whose
year is a placeholder beside a real holder (`Copyright (C) YEAR Free Software
Foundation`) are kept out of training and scoring: reviewers keep them in some
files and reject them in others, so only the file can decide. `predict_with_scores`
always flags them for review.

### Your own CSV

```csv
text,label
"Copyright 2024 Siemens AG",0
"src/lib/c/tests/testlibs",1
```

The columns `text`/`label` and `copyright`/`falsePositive` are detected
automatically; for other names use `--text-col` and `--label-col`.
For repeatable releases, use the standard column names and register the CSV in
the manifest's `extra_csvs` list, relative to the manifest directory. For example,
`"extra_csvs": ["team_labels.csv"]` includes `datasets/team_labels.csv` on every
retrain, even when another file triggered it. Local `--csv` inputs are one-off
experiments; CI refuses unregistered inputs.

## The quality gate

On the held-out OSSelot packages, a candidate must:

1. reject no more real copyrights silently than the current model,
2. let through no more noise silently than the current model,
3. flag at most one percentage point more distinct texts for review,
4. newly fail **none** of `datasets/regression_cases.csv`,
5. reach `--min-f1` on noise (CI default 0.9).

The gate judges what `SafaaAgent.decide()` delivers, the contract FOSSology's decider
calls: a finding flagged for review stays active and unedited, so only an error
without a review flag ("silently") reaches a user. Raw `predict()` errors and the
review share by occurrence are reported but do not decide; FOSSology shows identical
statements as one row. Candidate metrics are computed through the production scoring
API using the serialized classifier, vectorizer, and rounded calibration values.

The detector's decision point is tuned so that at most 0.5% of real copyrights are
rejected in cross-validation; rejecting a real copyright costs a reviewer a missed
notice, so that is the constraint and catching noise is what is maximised.

## Running locally

```bash
poetry install
python scripts/train_and_release.py                         # repository datasets only
python scripts/train_and_release.py --csv my_data.csv       # plus your data
```

The candidate, `report.json` (every metric, plus each held-out text the candidate
fixed or broke) and `false_positive_detection_model.json` land in `trained_model/`.
The report records the actual model seed, configuration, source/data hashes and
artifact checksums. Fold feature matrices are cached across classifier settings;
only use trusted output/cache directories because these caches contain pickles.
To use a passing candidate, copy `false_positive_detection_model.npz` and its metadata into
`Safaa/src/safaa/models/` and `report.json` to `datasets/false_positive_detection_report.json`,
then run `poetry run pytest -q`. In CI the release job runs the test suite with the candidate
in place before it opens the pull request, since a pull request opened with `GITHUB_TOKEN`
runs no workflow.
If training with `--entity-recognizer`, replace the entity directory with the
candidate's matching directory as part of the same bundle. Keep the old bundle
available for rollback; never update an installation while it is serving scans.

## Running in GitHub Actions

Changing a CSV or the manifest under `datasets/` on `main` retrains automatically;
so does **Actions → "Train and Release Model" → Run workflow**. All registered
sources are read every time. Correction files are applied only as corrections.
A passing candidate is proposed as a pull request with its exact report;
a failed gate stops the run without replacing the shipped artifacts.

Pull requests opened with the default `GITHUB_TOKEN` do not trigger other
workflows. Run the checks on the model PR by hand, or give the workflow a token
from a GitHub App.

## Refreshing the OSSelot dataset (maintainers)

`datasets/osselot_dataset.csv` is built from source, not downloaded:

1. Build FOSSology's copyright agent from the commit **before** its cleanup stage
   (`85b24694d^`), so the findings are what the scanner really emits:
   ```bash
   git -C fossology worktree add --detach ../safaa-work/fo-precleanup 85b24694d^
   cmake -S ../safaa-work/fo-precleanup -B ../safaa-work/fo-precleanup/build -GNinja
   cmake --build ../safaa-work/fo-precleanup/build --target copyright
   ```
2. With a [Thesmo](https://github.com/fossology/thesmo) checkout for the pinned
   package list and fetcher:
   ```bash
   python scripts/build_osselot_dataset.py \
     --agent ../safaa-work/fo-precleanup/build/src/copyright/agent/copyright \
     --conf  ../safaa-work/fo-precleanup/src/copyright/agent/copyright.conf \
     --thesmo ../thesmo --tier all --fetch --drop-trees --out ../safaa-work/osselot
   cp ../safaa-work/osselot/dataset.csv datasets/osselot_dataset.csv
   ```
   Files OSSelot recorded nothing for are not labelled; findings that match a
   reviewer's statement only partly, or look like a statement but match none, go to
   `review.csv` and never train.

## Declutter quality

`declutter()` is rule-based: source escapes, markup, licence text and postal addresses
are removed, and credits inside removed licence text ("Contributed by ...", translators'
"Name <contact>, years") are kept. On held-out OSSelot data every variant that let the
learned model cut text lost holders that follow the main one ("..., and suzuki toshiya",
"ELL-i open source co-operative") or author credits reviewers keep, so the model is no
longer used at runtime; `SafaaAgent.declutter_model` still loads it on demand.

`datasets/declutter_benchmark.csv` holds the held-out packages' real findings with the
statements reviewers kept; `tests/test_agent.py::test_declutter_benchmark` fails if a
change loses more holders, adds junk or agrees less with the reviewers.

## Retraining the declutter model (research)

```bash
python scripts/retrain_declutter.py --findings ../safaa-work/osselot/findings.csv \
  --report trained_model/report.json --out ../safaa-work/declutter
```

It trains on the reviewers' statements located inside the raw findings, plus
`datasets/json/declutter_dataset.jsonl`, and scores the shipped and the candidate
model on the held-out packages: statements whose holder is lost (must be 0), holder
fully kept, junk words, and exact agreement with the reviewer. Any missing holder
word counts as loss; retaining a year or one name fragment is insufficient.
All located curated statements are considered, not just the first matched holder.
Normalized holdout texts are excluded from both OSSelot and legacy training.
The script exits unsuccessfully if holder loss is nonzero or another metric
regresses. Do not promote a failed candidate's `models/declutter_model`.
