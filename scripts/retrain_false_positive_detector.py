#!/usr/bin/env python3

# SPDX-FileCopyrightText: © 2026 Fossology contributors
# SPDX-License-Identifier: LGPL-2.1-only
"""
Retrain the false-positive detector from scratch.

Data:
  --legacy   the repository dataset (copyright,falsePositive)
  --osselot  dataset.csv from build_osselot_dataset.py (text,label,count,packages)

OSSelot packages are held out whole for testing. Grouped cross-validation picks
the configuration with the best noise recall at --min-real-recall. The
candidate is written to --out.
"""

import argparse
import copy
import hashlib
import itertools
import json
import logging
import math
import os
import pickle
import re
import shutil
import sys
import warnings
from datetime import datetime, timezone

import pandas as pd
import sklearn
import spacy
from joblib import Memory, Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

import safaa.Safaa as safaa_module
from safaa.Safaa import (CONTRACT, LINEAR_MODEL_FILE, METADATA_FILE, PREPROCESSING_VERSION, SafaaAgent,
                         context_dependent, load_linear_model, preprocessing_fingerprint, save_linear_model)

LOG = logging.getLogger("retrain")

GRID = {
    "loss": ["hinge", "modified_huber", "log_loss"],
    "alpha": [1e-6, 1e-5, 1e-4],
    "class_weight": [None, "balanced"],
    "ngram_range": [(1, 2), (1, 3)],
    "min_df": [1, 2],
    "sublinear_tf": [False, True],
}

MANIFEST = "datasets/training_manifest.json"
VECTORIZER_KEYS = ("ngram_range", "min_df", "sublinear_tf")


def load_manifest(path):
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("version") != 1:
        raise ValueError("Unsupported training manifest version")
    for key in ("extra_csvs", "test_packages"):
        values = manifest.get(key)
        if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
            raise ValueError("Manifest %s must be a list of nonempty strings" % key)
        if len(values) != len(set(values)):
            raise ValueError("Duplicate entries in manifest %s" % key)
    if not manifest["test_packages"]:
        raise ValueError("The manifest must reserve held-out packages")
    return manifest


def text_key(text):
    """Normalize formatting only, without merging different holders."""
    return " ".join(str(text).casefold().split())


def training_csvs(manifest_path, extras=()):
    manifest = load_manifest(manifest_path)
    paths = [os.path.join(os.path.dirname(manifest_path), p) for p in manifest["extra_csvs"]] + list(extras)
    return list(dict.fromkeys(os.path.abspath(p) for p in paths))


def metrics(y_true, y_pred):
    """Recall of each class, precision on noise, and the confusion counts."""
    (rr, rf), (fr, ff) = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    real_recall = rr / (rr + rf) if rr + rf else 1.0
    fp_recall = ff / (fr + ff) if fr + ff else 1.0
    fp_precision = ff / (rf + ff) if rf + ff else 1.0
    f1 = 2 * fp_precision * fp_recall / (fp_precision + fp_recall) if fp_precision + fp_recall else 0.0
    return {"real_recall": round(real_recall, 4), "fp_recall": round(fp_recall, 4),
            "fp_precision": round(fp_precision, 4), "fp_f1": round(f1, 4),
            "real_rejected": rf, "noise_missed": fr, "n": rr + rf + fr + ff}


MAX_ITER = 50


def make(cfg, seed):
    vec = TfidfVectorizer(ngram_range=cfg["ngram_range"], min_df=cfg["min_df"],
                          sublinear_tf=cfg["sublinear_tf"])
    clf = SGDClassifier(loss=cfg["loss"], alpha=cfg["alpha"], class_weight=cfg["class_weight"],
                        max_iter=cfg.get("max_iter", MAX_ITER), tol=1e-4, random_state=seed)
    return vec, clf


def shift_for(scores, labels, min_real_recall):
    """Threshold that keeps real-copyright recall at min_real_recall."""
    real = sorted((s for s, y in zip(scores, labels) if y == 0), reverse=True)
    allowed = int((1 - min_real_recall) * len(real))
    return real[allowed] if allowed < len(real) else float("-inf")


def silent(y_true, y_pred, flagged, counts):
    """Errors outside the review band; review share per text and per occurrence."""
    return {"real_rejected": sum(1 for y, p, f in zip(y_true, y_pred, flagged) if y == 0 and p == 1 and not f),
            "noise_missed": sum(1 for y, p, f in zip(y_true, y_pred, flagged) if y == 1 and p == 0 and not f),
            "flagged_share": round(sum(flagged) / max(len(flagged), 1), 4),
            "flagged_share_weighted": round(sum(c for c, f in zip(counts, flagged) if f) / max(sum(counts), 1), 4)}


def fit_classifier(cfg, X, labels, seed):
    """Average linear weights across seeds, using the same feature matrix."""
    _, clf = make(cfg, seed)
    clf.fit(X, labels)
    seeds = cfg.get("seeds", 1)
    if seeds > 1:
        coef, intercept = clf.coef_.copy(), clf.intercept_.copy()
        for k in range(1, seeds):
            _, other = make(cfg, seed + k)
            other.fit(X, labels)
            coef += other.coef_
            intercept += other.intercept_
        clf.coef_, clf.intercept_ = coef / seeds, intercept / seeds
    return clf


def fit(cfg, texts, labels, seed):
    vec, _ = make(cfg, seed)
    return vec, fit_classifier(cfg, vec.fit_transform(texts), labels, seed)


def fold_features(train, validation, settings):
    vec = TfidfVectorizer(**settings)
    return vec.fit_transform(train), vec.transform(validation)


def oof_scores(cfg, Xtr, ytr, folds, seed, features=fold_features):
    """Each training text's score from the fold model that did not see it."""
    scores = [0.0] * len(ytr)
    for tr, va in folds:
        X, validation = features([Xtr[i] for i in tr], [Xtr[i] for i in va],
                                 {k: cfg[k] for k in VECTORIZER_KEYS})
        clf = fit_classifier(cfg, X, [ytr[i] for i in tr], seed)
        for i, sc in zip(va, clf.decision_function(validation)):
            scores[i] = float(sc)
    return scores


def cross_validate(cfg, Xtr, ytr, folds, seed, min_real_recall, features=fold_features):
    """Return the configuration, metrics and reusable out-of-fold scores."""
    scores = oof_scores(cfg, Xtr, ytr, folds, seed, features)
    shift = shift_for(scores, ytr, min_real_recall)
    m = metrics(ytr, [1 if sc > shift else 0 for sc in scores])
    m["shift"] = round(shift, 6)
    return cfg, m, scores


def preprocess(agent, texts, version):
    """SafaaAgent's preprocessing of the given version, whatever model it loaded."""
    preprocessor = copy.copy(agent)
    preprocessor.preprocessing_version = version
    return preprocessor.preprocess_data(texts)


def calibrate(scores, labels, max_review):
    """(slope, (low, high), margin): logistic calibration and a review band of at most max_review."""
    s = [[x] for x in scores]
    slope = float(LogisticRegression(fit_intercept=False, C=1e4).fit(s, labels).coef_[0][0])
    margin = sorted(abs(x) for x in scores)[max(0, int(max_review * len(scores)) - 1)]

    def prob(x):
        return 1.0 / (1.0 + math.exp(-max(min(slope * x, 50), -50)))
    if slope <= 0:
        raise ValueError("Calibration must preserve the classifier's decision direction")
    return slope, (round(prob(-margin), 4), round(prob(margin), 4)), margin


def preprocess_cached(agent, texts, cache_path, version):
    """Run SafaaAgent's own preprocessing once per distinct text."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as fh:
            cache = pickle.load(fh)
    todo = sorted({t for t in texts if t not in cache})
    if todo:
        LOG.info("preprocessing %d new texts (spaCy entity pass)...", len(todo))
        for t, p in zip(todo, preprocess(agent, todo, version)):
            cache[t] = p
        with open(cache_path + ".part", "wb") as fh:
            pickle.dump(cache, fh)
        os.replace(cache_path + ".part", cache_path)
    return [cache[t] for t in texts]


def pattern_key(text, words=10):
    """First words with numbers blanked, to cap near-duplicates."""
    tokens = re.findall(r"[a-z]+|\d+", text.lower())[:words]
    return " ".join("9" if t.isdigit() else t for t in tokens)


def cap_patterns(df, cap, seed):
    """At most `cap` rows per (pattern, label), chosen reproducibly."""
    if not cap:
        return df, 0
    shuffled = df.sample(frac=1.0, random_state=seed)
    keys = shuffled["text"].map(pattern_key)
    kept = shuffled[shuffled.groupby([keys, shuffled["label"]]).cumcount() < cap]
    return kept.sort_index(), len(df) - len(kept)


def apply_corrections(legacy, path):
    """Relabel or drop rows; a correction that matches nothing is an error."""
    fixes = pd.read_csv(path, keep_default_na=False)
    stale = []
    for _, f in fixes.iterrows():
        hit = (legacy["text"] == f["copyright"]) & (legacy["label"] == int(float(f["old_label"])))
        if not hit.any():
            stale.append(int(f["line"]))
        elif f["action"] == "exclude":
            legacy = legacy[~hit]
        else:
            legacy.loc[hit, "label"] = int(float(f["new_label"]))
    if stale:
        raise SystemExit("corrections no longer match the dataset at lines %s; review %s" % (stale, path))
    return legacy, fixes["action"].value_counts().to_dict()


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", default="datasets/false_positive_detection_dataset.csv",
                    help="repository dataset; pass an empty string to train on OSSelot alone")
    ap.add_argument("--corrections", default="datasets/false_positive_detection_corrections.csv",
                    help="reviewed relabels/exclusions for --legacy; pass an empty string to use none")
    ap.add_argument("--osselot", required=True, help="dataset.csv from build_osselot_dataset.py")
    ap.add_argument("--osselot-corrections", default="datasets/osselot_corrections.csv",
                    help="reviewed relabels/exclusions for --osselot; pass an empty string to use none")
    ap.add_argument("--extra", action="append", default=[],
                    help="more labelled data (text,label columns); trains only, never scored. Repeatable")
    ap.add_argument("--manifest", default=MANIFEST, help="versioned corpus and held-out package manifest")
    ap.add_argument("--baseline-model-dir", default=None, help="unchanged baseline model bundle")
    ap.add_argument("--entity-recognizer", default=None, help="candidate entity recognizer outside the baseline bundle")
    ap.add_argument("--out", required=True, help="directory for the candidate model and report")
    ap.add_argument("--min-real-recall", type=float, default=0.995)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 2)), help="parallel CV workers")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-seed", type=int, default=None, help="classifier seed (default: --seed)")
    ap.add_argument("--max-iter", type=int, default=MAX_ITER, help="classifier epochs")
    ap.add_argument("--model-seeds", type=int, default=5, help="average the classifier over this many seeds")
    ap.add_argument("--config", default=None, help="JSON configuration to use instead of the grid search")
    ap.add_argument("--preprocessing-version", type=int, default=PREPROCESSING_VERSION,
                    help="SafaaAgent preprocessing to train with (default: the newest)")
    ap.add_argument("--regression", default="datasets/regression_cases.csv",
                    help="hand-verified cases a candidate must not newly fail; empty string to skip")
    ap.add_argument("--max-review", type=float, default=0.05,
                    help="share of texts the review band may hold, nearest the decision boundary")
    ap.add_argument("--max-per-pattern", type=int, default=20,
                    help="cap near-duplicate texts per pattern and label, in train and test alike (0: no cap)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    warnings.filterwarnings("ignore", category=UserWarning)
    os.makedirs(args.out, exist_ok=True)
    model_seed = args.seed if args.model_seed is None else args.model_seed
    manifest = load_manifest(args.manifest)
    test_pkgs = set(manifest["test_packages"])
    agent = SafaaAgent(model_dir=args.baseline_model_dir)
    baseline_dir = os.path.realpath(os.path.dirname(agent.false_positive_detector_path))
    if os.path.commonpath([os.path.realpath(args.out), baseline_dir]) == baseline_dir:
        raise ValueError("Candidate output must be outside the baseline bundle")
    baseline_test = set(agent.metadata.get("data", {}).get("test_packages", []))
    if baseline_test and baseline_test != test_pkgs:
        raise ValueError("Holdout differs from the baseline; do not evaluate on its training packages")
    candidate = copy.copy(agent)
    if args.entity_recognizer:
        candidate.entity_recognizer_path = args.entity_recognizer
        candidate.entity_recognizer = spacy.load(args.entity_recognizer)
    if not 1 <= args.preprocessing_version <= PREPROCESSING_VERSION:
        ap.error("unsupported preprocessing version")
    if not 0 < args.min_real_recall <= 1 or not 0 < args.max_review < 1:
        ap.error("require 0 < min-real-recall <= 1 and 0 < max-review < 1")
    if args.folds < 2 or args.model_seeds < 1 or args.max_iter < 1:
        ap.error("require folds >= 2, model-seeds >= 1 and max-iter >= 1")

    if args.legacy:
        legacy = pd.read_csv(args.legacy)
        legacy = pd.DataFrame({"text": legacy["copyright"].astype(str),
                               "label": legacy["falsePositive"].astype(int)})
        corrected = {}
        if args.corrections:
            legacy, corrected = apply_corrections(legacy, args.corrections)
            LOG.info("legacy corrections applied: %s", corrected)
        legacy = legacy.drop_duplicates()
    else:
        legacy = pd.DataFrame({"text": pd.Series(dtype=str), "label": pd.Series(dtype=int)})
        corrected = {}
    osl = pd.read_csv(args.osselot, keep_default_na=False)
    osl["label"] = osl["label"].astype(int)
    osl["pkgs"] = osl["packages"].str.split(";")

    # --- hold out whole packages ---
    packages = sorted({p for ps in osl["pkgs"] for p in ps})
    if not test_pkgs <= set(packages):
        raise ValueError("Dataset is missing reserved packages: %s" % sorted(test_pkgs - set(packages)))
    osl_corrected = {}
    if args.osselot_corrections:
        osl, osl_corrected = apply_corrections(osl, args.osselot_corrections)
        LOG.info("OSSelot corrections applied: %s", osl_corrected)
    in_test = osl["pkgs"].apply(lambda ps: any(p in test_pkgs for p in ps))
    ctx = {"legacy": int(legacy["text"].map(context_dependent).sum()),
           "osselot": int(osl["text"].map(context_dependent).sum())}
    legacy = legacy.loc[~legacy["text"].map(context_dependent).astype(bool)]
    osl = osl.loc[~osl["text"].map(context_dependent).astype(bool)]
    in_test = in_test[osl.index]
    LOG.info("placeholder year beside a concrete holder, left out as context-dependent: %s", ctx)
    test, osl_train = osl[in_test], osl[~in_test]
    reserved = set(test["text"].map(text_key))
    if args.regression:
        reserved.update(pd.read_csv(args.regression, keep_default_na=False)["text"].map(text_key))
    test, capped_test = cap_patterns(test, args.max_per_pattern, args.seed)
    if set(test["label"]) != {0, 1}:
        raise ValueError("Held-out data must contain both real copyrights and noise")

    # --- training set: legacy + OSSelot train packages, minus anything in test ---
    leak = legacy["text"].map(text_key).isin(reserved)
    LOG.info("legacy rows identical to a held-out text, kept out of training: %d", int(leak.sum()))
    extra_paths = training_csvs(args.manifest, args.extra)
    extra_frames = []
    for path in extra_paths:
        frame = pd.read_csv(path, keep_default_na=False)
        frame = frame.rename(columns={"copyright": "text", "falsePositive": "label"})
        if not {"text", "label"} <= set(frame) or not set(frame["label"].astype(str)) <= {"0", "1"}:
            raise ValueError("Expected labelled text/copyright and label/falsePositive columns in %s" % path)
        extra_frames.append(frame[["text", "label"]])
    extra = pd.concat(extra_frames or [pd.DataFrame({"text": pd.Series(dtype=str), "label": pd.Series(dtype=int)})])
    extra["label"] = extra["label"].astype(int)
    extra = extra[~extra["text"].map(text_key).isin(reserved) & ~extra["text"].map(context_dependent)]
    osl_train = osl_train[~osl_train["text"].map(text_key).isin(reserved)]
    if len(extra):
        LOG.info("extra training rows: %d from %s", len(extra), args.extra)
    train = pd.concat([
        legacy[~leak].assign(group="legacy"),
        extra.assign(group="legacy"),
        osl_train[["text", "label"]].assign(group=osl_train["pkgs"].str[0]),
    ], ignore_index=True)
    train["key"] = train["text"].map(text_key)
    labels_per_text = train.groupby("key")["label"].nunique()
    conflicted = set(labels_per_text[labels_per_text > 1].index)
    if conflicted:
        LOG.info("texts labelled both ways across sources, dropped: %d", len(conflicted))
        for t in sorted(conflicted)[:10]:
            LOG.info("   conflict: %r", t[:100])
    train = train[~train["key"].isin(conflicted)].drop_duplicates("key").reset_index(drop=True)
    train, capped_train = cap_patterns(train, args.max_per_pattern, args.seed)
    train = train.reset_index(drop=True)
    LOG.info("near-duplicates capped at %d per pattern: %d dropped from train, %d from test",
             args.max_per_pattern, capped_train, capped_test)
    # Legacy rows have no package; spread them over the folds at random.
    legacy_rows = train["group"] == "legacy"
    train.loc[legacy_rows, "group"] = ["legacy-%d" % (i % args.folds) for i in range(int(legacy_rows.sum()))]
    LOG.info("train: %d texts (%d legacy, %d osselot from %d packages) | test: %d texts from %d held-out packages",
             len(train), int(legacy_rows.sum()), int((~legacy_rows).sum()), len(packages) - len(test_pkgs),
             len(test), len(test_pkgs))
    LOG.info("train labels %s | test labels %s", train["label"].value_counts().to_dict(),
             test["label"].value_counts().to_dict())

    version = args.preprocessing_version
    fingerprint = preprocessing_fingerprint(candidate.entity_recognizer_path, version)
    # Keyed by preprocessing fingerprint and code.
    with open(safaa_module.__file__, "rb") as fh:
        code = hashlib.sha256(fh.read()).hexdigest()[:12]
    cache = os.path.join(args.out, "preprocess_cache_%s_%s.pkl" % (fingerprint.replace(":", "_"), code))
    Xtr = preprocess_cached(candidate, train["text"].tolist(), cache, version)
    Xte = preprocess_cached(candidate, test["text"].tolist(), cache, version)
    ytr, yte = train["label"].tolist(), test["label"].tolist()
    groups = train["group"].tolist()

    # --- grouped cross-validation on the training side only ---
    folds = list(GroupKFold(n_splits=args.folds).split(Xtr, ytr, groups))
    keys = list(GRID)
    configs = [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]
    if args.config:
        fixed = json.loads(args.config)
        configs = [{k: tuple(v) if isinstance(v, list) else v for k, v in fixed.items()}]
    configs = [dict(c, max_iter=args.max_iter) for c in configs]
    features = Memory(os.path.join(args.out, "fold_cache"), verbose=0).cache(fold_features)
    LOG.info("cross-validating %d configurations x %d folds on %d workers...", len(configs), len(folds), args.jobs)
    runs = Parallel(n_jobs=args.jobs, return_as="generator")(
        delayed(cross_validate)(cfg, Xtr, ytr, folds, model_seed, args.min_real_recall, features) for cfg in configs)
    results, best, best_rank = [], None, None
    for result in runs:
        c, m, _ = result
        results.append((c, m))
        rank = (m["fp_recall"], m["real_recall"], m["fp_f1"])
        if best_rank is None or rank > best_rank:
            best, best_rank = result, rank
    cfg, cv, scores = best
    if args.model_seeds > 1:
        cfg = dict(cfg, seeds=args.model_seeds)
        _, cv, scores = cross_validate(cfg, Xtr, ytr, folds, model_seed, args.min_real_recall, features)
    LOG.info("chosen %s", cfg)
    LOG.info("CV at its threshold %s", cv)

    # --- fit on all training data; score both models on the held-out packages ---
    vec, clf = fit(cfg, Xtr, ytr, model_seed)
    # Bake the threshold into the intercept.
    clf.intercept_ = clf.intercept_ - cv["shift"]
    # --- confidence: calibrate on out-of-fold scores, measured at the same boundary ---
    shifted = [x - cv["shift"] for x in scores]
    slope, band, _ = calibrate(shifted, ytr, args.max_review)
    model_path = os.path.join(args.out, LINEAR_MODEL_FILE)
    save_linear_model(model_path, vec, clf)
    candidate.vectorizer, candidate.false_positive_detector = load_linear_model(model_path)
    candidate.preprocessing_version = version
    candidate.metadata = {"calibration": {"slope": round(slope, 6)}, "review_band": list(band)}
    new_scored = candidate.predict_with_scores(test["text"].tolist())
    new_pred = [int(s["prediction"] == "f") for s in new_scored]
    in_band = [s["needs_review"] for s in new_scored]
    te_err = [p != y for p, y in zip(new_pred, yte)]
    te_counts = test["count"].astype(int).tolist() if "count" in test else [1] * len(test)
    review = {"slope": round(slope, 6), "band": band,
              "held_out_share_flagged": round(sum(in_band) / len(in_band), 4),
              "held_out_errors_flagged": "%d of %d" % (sum(e and b for e, b in zip(te_err, in_band)), sum(te_err))}
    LOG.info("calibration and review band: %s", review)
    old_scored = agent.predict_with_scores(test["text"].tolist())
    old_pred = [1 if s["prediction"] == "f" else 0 for s in old_scored]
    old_flags = [bool(s["needs_review"]) for s in old_scored]
    seen = set(Xtr)
    novel = [i for i, x in enumerate(Xte) if x not in seen]
    report = {
        "held_out": {"shipped": metrics(yte, old_pred), "candidate": metrics(yte, new_pred)},
        "held_out_silent": {"shipped": silent(yte, old_pred, old_flags, te_counts),
                            "candidate": silent(yte, new_pred, in_band, te_counts)},
        "held_out_novel": {"shipped": metrics([yte[i] for i in novel], [old_pred[i] for i in novel]),
                           "candidate": metrics([yte[i] for i in novel], [new_pred[i] for i in novel])},
    }
    for scope, r in report.items():
        for name in ("shipped", "candidate"):
            LOG.info("%-15s %-9s %s", scope, name, r[name])

    # --- regression cases, as decide() delivers them: right, or left to a reviewer ---
    regression = None
    if args.regression:
        cases = pd.read_csv(args.regression, keep_default_na=False)
        cases = cases[~cases["text"].map(context_dependent)]
        texts = cases["text"].tolist()
        want = cases["label"].astype(int).tolist()
        old = agent.decide(texts, clutter=False)
        old_ok = [int(d["is_copyright"] == "f") == w or d["needs_review"] for d, w in zip(old, want)]
        new = candidate.decide(texts, clutter=False)
        new_ok = [int(d["is_copyright"] == "f") == w or d["needs_review"] for d, w in zip(new, want)]
        regression = {"cases": len(want), "shipped_pass": sum(old_ok), "candidate_pass": sum(new_ok),
                      "reviewed_errors": [t for t, d, w in zip(texts, new, want)
                                          if d["needs_review"] and int(d["is_copyright"] == "f") != w],
                      "newly_failed": [t for t, o, n in zip(cases["text"], old_ok, new_ok) if o and not n],
                      "still_failing": [t for t, o, n in zip(cases["text"], old_ok, new_ok) if not o and not n]}
        LOG.info("regression cases: shipped %d/%d, candidate %d/%d, newly failed %d", sum(old_ok), len(want),
                 sum(new_ok), len(want), len(regression["newly_failed"]))
        for t in regression["newly_failed"]:
            LOG.info("   NEWLY FAILED: %r", t[:100])

    # Held-out texts where the two models disagree: exactly one of them is right.
    differ = [{"text": t, "label": y, "shipped": o, "candidate": n}
              for t, y, o, n in zip(test["text"], yte, old_pred, new_pred) if o != n]

    if args.entity_recognizer:
        shutil.copytree(args.entity_recognizer, os.path.join(args.out, "entity_recognizer"))
    out = {
        "built": datetime.now(timezone.utc).isoformat(),
        "sklearn": sklearn.__version__, "python": sys.version.split()[0], "seed": args.seed, "model_seed": model_seed,
        "runtime_sha256": sha256(safaa_module.__file__),
        "trainer_sha256": sha256(__file__),
        "baseline_artifacts": {os.path.basename(p): sha256(p) for p in (
            agent.linear_model_path, agent.false_positive_detector_path, agent.vectorizer_path) if os.path.exists(p)},
        "artifacts": {LINEAR_MODEL_FILE: sha256(model_path)},
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "min_real_recall": args.min_real_recall,
        "cv": cv,
        "data": {"legacy_sha256": sha256(args.legacy) if args.legacy else None,
                 "corrections_sha256": sha256(args.corrections) if args.legacy and args.corrections else None,
                 "corrections_applied": corrected,
                 "osselot_sha256": sha256(args.osselot),
                 "osselot_corrections_sha256": sha256(args.osselot_corrections) if args.osselot_corrections else None,
                 "osselot_corrections_applied": osl_corrected,
                 "manifest_sha256": sha256(args.manifest), "manifest": manifest,
                 "extra": {p: sha256(p) for p in extra_paths},
                 "regression_sha256": sha256(args.regression) if args.regression else None,
                 "train": len(train), "test": len(test), "test_novel": len(novel),
                 "conflicts_dropped": len(conflicted), "test_packages": sorted(test_pkgs),
                 "context_dependent_dropped": ctx,
                 "max_per_pattern": args.max_per_pattern,
                 "near_duplicates_dropped": {"train": capped_train, "test": capped_test}},
        **report,
        "preprocessing_version": version,
        "review": review,
        "regression": regression,
        "fixed_by_candidate": [d for d in differ if d["candidate"] == d["label"]],
        "broken_by_candidate": [d for d in differ if d["shipped"] == d["label"]],
        "cv_all": [{"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}, **m}
                   for c, m in results],
    }
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    metadata = {
        "contract": CONTRACT,
        "preprocessing_version": version,
        "preprocessing_fingerprint": fingerprint,
        "calibration": {"slope": round(slope, 6)},
        "review_band": list(band),
        "built": out["built"], "sklearn": out["sklearn"], "config": out["config"],
        "decision_shift": cv["shift"], "min_real_recall": args.min_real_recall,
        # How the held-out set was drawn, so a test can rebuild it exactly.
        "seed": args.seed, "model_seed": model_seed,
        "artifacts": out["artifacts"],
        "training_report_sha256": sha256(os.path.join(args.out, "report.json")),
        "held_out": report["held_out"]["candidate"], "held_out_novel": report["held_out_novel"]["candidate"],
        "shipped_on_held_out": report["held_out"]["shipped"],
        "cv": {k: v for k, v in cv.items() if k != "shift"},
        "review": review,
        # Cases this model is known to get wrong; the test suite fails on any other.
        "regression": {"evaluation": "decide", "cases": (regression or {}).get("cases"),
                       "known_failures": (regression or {}).get("still_failing", [])
                       + (regression or {}).get("newly_failed", [])},
        "data": out["data"],
    }
    with open(os.path.join(args.out, METADATA_FILE), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=str)
    LOG.info("candidate written to %s (fixed %d, broke %d held-out texts vs shipped)", args.out,
             len(out["fixed_by_candidate"]), len(out["broken_by_candidate"]))


if __name__ == "__main__":
    main()
