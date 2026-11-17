# SPDX-FileCopyrightText: © 2026 Fossology contributors
# SPDX-License-Identifier: LGPL-2.1-only
"""The release gate and the data handling of the training scripts."""

import os
import sys
import json

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import retrain_false_positive_detector as rt  # noqa: E402
import train_and_release as tr  # noqa: E402


def report(cand_real=5, cand_noise=30, cur_real=39, cur_noise=100, f1=0.97, newly=()):
    m = {"real_rejected": cand_real, "noise_missed": cand_noise, "fp_f1": f1}
    return {"held_out": {"candidate": m, "shipped": {"real_rejected": cur_real, "noise_missed": cur_noise}},
            "regression": {"newly_failed": list(newly)}}


def silent_report(cand=(3, 14, 0.020), cur=(3, 14, 0.021), newly=()):
    r = report(newly=newly)
    r["held_out_silent"] = {"candidate": dict(zip(("real_rejected", "noise_missed", "flagged_share"), cand)),
                            "shipped": dict(zip(("real_rejected", "noise_missed", "flagged_share"), cur))}
    return r


def test_gate_judges_what_decide_delivers():
    """Two more raw rejections, both flagged for review: decide() keeps them active."""
    r = silent_report()
    r["held_out"]["candidate"]["real_rejected"] = 6
    r["held_out"]["shipped"]["real_rejected"] = 4
    assert tr.gate(r, 0.9) == (True, [])


@pytest.mark.parametrize("cand,why", [
    ((4, 14, 0.020), "silently rejects more real copyrights"),
    ((3, 15, 0.020), "silently lets through more noise"),
    ((3, 14, 0.032), "flags more for review"),     # cannot pass by widening the band
])
def test_silent_gate_refuses(cand, why):
    passed, reasons = tr.gate(silent_report(cand=cand), 0.9)
    assert not passed and any(why in r for r in reasons)


def test_gate_passes_a_better_model():
    assert tr.gate(report(), 0.9) == (True, [])


@pytest.mark.parametrize("kwargs,why", [
    ({"cand_real": 40}, "rejects more real copyrights"),
    ({"cand_noise": 101}, "lets through more noise"),
    ({"newly": ["Copyright (c) Luca Barbato"]}, "newly fails"),
    ({"f1": 0.5}, "noise F1"),
])
def test_gate_refuses(kwargs, why):
    passed, reasons = tr.gate(report(**kwargs), 0.9)
    assert not passed and any(why in r for r in reasons)


def test_gate_refuses_trading_real_copyrights_for_noise():
    """Catching all the noise does not buy one more rejected real copyright."""
    passed, _ = tr.gate(report(cand_real=40, cand_noise=0), 0.0)
    assert not passed


@pytest.mark.parametrize("columns,requested,expected", [
    (["text", "label"], None, "text"),
    (["copyright", "falsePositive"], None, "copyright"),
    (["stmt", "fp"], "stmt", "stmt"),
])
def test_resolve_column(columns, requested, expected):
    assert tr.resolve_column(columns, requested, tr.TEXT_COL_CANDIDATES, "text") == expected


def test_resolve_column_fails_loudly():
    with pytest.raises(SystemExit):
        tr.resolve_column(["stmt", "fp"], None, tr.TEXT_COL_CANDIDATES, "text")


def test_corrections_apply_and_refuse_stale(tmp_path):
    legacy = pd.DataFrame({"text": ["a", "b", "c"], "label": [0, 1, 0]})
    good = tmp_path / "good.csv"
    pd.DataFrame([{"line": 2, "action": "relabel", "old_label": 0, "new_label": 1, "reason": "", "copyright": "a"},
                  {"line": 3, "action": "exclude", "old_label": 1, "new_label": "", "reason": "", "copyright": "b"}]
                 ).to_csv(good, index=False)
    fixed, counts = rt.apply_corrections(legacy.copy(), str(good))
    assert fixed.set_index("text")["label"].to_dict() == {"a": 1, "c": 0}
    stale = tmp_path / "stale.csv"
    pd.DataFrame([{"line": 4, "action": "relabel", "old_label": 1, "new_label": 0, "reason": "", "copyright": "c"}]
                 ).to_csv(stale, index=False)
    with pytest.raises(SystemExit, match="lines \\[4\\]"):
        rt.apply_corrections(legacy.copy(), str(stale))


def test_pattern_cap_keeps_distinct_holders():
    df = pd.DataFrame({"text": ["copyright.html Generated using tools/cldr x%d{" % i for i in range(30)]
                       + ["Copyright (C) 2019 Holder Number %s" % h for h in "ABCDEFGHIJ"],
                       "label": [1] * 30 + [0] * 10})
    capped, dropped = rt.cap_patterns(df, 20, 0)
    assert dropped == 10 and (capped["label"] == 0).sum() == 10


def test_shift_meets_the_real_recall_target():
    scores = [i / 100 for i in range(-50, 50)] + [0.9, 0.95]
    labels = [0] * 100 + [1, 1]
    shift = rt.shift_for(scores, labels, 0.99)
    rejected = sum(1 for s, y in zip(scores, labels) if y == 0 and s > shift)
    assert rejected <= 1


# The builder's marker rule must match SAFAA's.
@pytest.mark.parametrize("text", [
    "Copyright 2019 Jane Doe", "(c) 2019 Jane Doe", "© 2019 Jane Doe", "copyrighted by Jane", "Copyright &copy; 2019 X",
    "2007 - 2013, Nicolas François", "(C) Copyright IBM", "no marker here",
])
def test_builder_marker_rule_agrees_with_safaa(text):
    import build_osselot_dataset as builder
    import safaa.Safaa as S
    in_safaa = S.COPYRIGHT_MARKER_RE.search(text) or S.HTML_COPYRIGHT_RE.search(text)
    assert bool(builder.COPYRIGHT_MARKER.search(text)) == bool(in_safaa)


def test_manifest_persists_extras_and_holdout(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "extra_csvs": ["first.csv"], "test_packages": ["held"]}))
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    assert rt.training_csvs(str(manifest), [str(second)]) == [str(first), str(second)]
    assert rt.training_csvs(str(manifest)) == [str(first)]
    assert rt.load_manifest(manifest)["test_packages"] == ["held"]


def test_declutter_split_excludes_normalized_overlap():
    from retrain_declutter import split_findings
    rows = [{"package": "held", "text": "Copyright 2020 Jane Doe"},
            {"package": "train", "text": "copyright 2020  Jane\nDoe"},
            {"package": "train", "text": "Copyright 2020 John Roe"}]
    train, test = split_findings(rows, {"held"})
    assert train == [rows[2]] and test == [rows[0]]


@pytest.mark.parametrize("output", ["Copyright 2020", "Copyright 2020 Jane"])
def test_declutter_score_detects_missing_holder_parts(output):
    from retrain_declutter import score

    class Agent:
        def declutter(self, texts, predictions):
            return [output]

    row = {"text": "Copyright 2020 Jane Doe", "matched": "Copyright 2020 Jane Doe"}
    assert score(Agent(), [row])["lost"] == 1


def test_declutter_score_includes_second_curated_holder():
    from retrain_declutter import score

    class Agent:
        def declutter(self, texts, predictions):
            return ["Copyright 2020 Jane Doe"]

    row = {"text": "Copyright 2020 Jane Doe; Copyright 2021 John Roe",
           "matched": "Copyright 2020 Jane Doe", "curated": "Copyright 2020 Jane Doe | Copyright 2021 John Roe"}
    assert score(Agent(), [row])["lost"] == 1


def test_gate_counts_review_work_per_distinct_text():
    """FOSSology shows one row per distinct statement: occurrences are reported, not gated."""
    r = silent_report()
    r["held_out_silent"]["shipped"]["flagged_share_weighted"] = 0.02
    r["held_out_silent"]["candidate"]["flagged_share_weighted"] = 0.50
    assert tr.gate(r, 0.9) == (True, [])


def test_fold_cache_does_not_refit_for_classifier_settings(tmp_path, monkeypatch):
    from joblib import Memory
    calls = []
    original = rt.TfidfVectorizer.fit_transform

    def fit(self, texts, *args, **kwargs):
        calls.append(texts)
        return original(self, texts, *args, **kwargs)

    monkeypatch.setattr(rt.TfidfVectorizer, "fit_transform", fit)
    cfg = dict(loss="hinge", alpha=1e-4, class_weight=None, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    texts = ["real holder", "noise code", "real author", "noise prose"]
    labels = [0, 1, 0, 1]
    folds = [([0, 1], [2, 3]), ([2, 3], [0, 1])]
    features = Memory(str(tmp_path), verbose=0).cache(rt.fold_features)
    rt.cross_validate(cfg, texts, labels, folds, 42, 0.99, features)
    rt.cross_validate(dict(cfg, alpha=1e-5), texts, labels, folds, 42, 0.99, features)
    assert len(calls) == 2


def test_ci_requires_persistent_training_sources(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "extra_csvs": [], "test_packages": ["held"]}))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(sys, "argv", [
        "train_and_release", "--manifest", str(manifest),
        "--csv", str(tmp_path / "new.csv"), "--output-dir", str(tmp_path / "out"),
    ])
    with pytest.raises(SystemExit) as error:
        tr.main()
    assert error.value.code == 2


def test_failed_gate_never_replaces_release_artifacts(tmp_path, monkeypatch):
    candidate = rt.metrics([0, 0, 1], [1, 0, 1])
    baseline = rt.metrics([0, 0, 1], [0, 0, 1])
    (tmp_path / "report.json").write_text(json.dumps({
        "held_out": {"candidate": candidate, "shipped": baseline}, "regression": {"newly_failed": []},
    }))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(tr.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(tr.shutil, "copy2", lambda *args: pytest.fail("failed candidate must not be released"))
    monkeypatch.setattr(sys, "argv", ["train_and_release", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        tr.main()
    assert error.value.code == 1


def test_trainer_scores_saved_candidate_with_separate_entities(tmp_path, monkeypatch):
    import spacy
    from safaa.Safaa import SafaaAgent, preprocessing_fingerprint

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    manifest_path = os.path.join(root, rt.MANIFEST)
    held = rt.load_manifest(manifest_path)["test_packages"]
    rows = []
    for package in held + ["training-one", "training-two", "training-three"]:
        rows.extend([
            {"text": "Copyright 2020 Alice " + package, "label": 0, "count": 1, "packages": package},
            {"text": "copyright notice and conditions " + package, "label": 1, "count": 1, "packages": package},
        ])
    dataset = tmp_path / "dataset.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)
    extra = tmp_path / "extra.csv"
    pd.DataFrame([{"text": rows[0]["text"].upper(), "label": 0}]).to_csv(extra, index=False)
    regression = tmp_path / "regression.csv"
    pd.DataFrame([{"text": "Copyright 2021 Bob Roe", "label": 0, "reason": "real"},
                  {"text": "copyright notice, this list of conditions", "label": 1, "reason": "licence text"}]
                 ).to_csv(regression, index=False)
    entities, out = tmp_path / "entities", tmp_path / "out"
    spacy.blank("en").to_disk(entities)
    baseline = SafaaAgent()
    before = preprocessing_fingerprint(baseline.entity_recognizer_path)
    cfg = dict(loss="hinge", alpha=1e-4, class_weight=None, ngram_range=[1, 2], min_df=1, sublinear_tf=True)
    monkeypatch.setattr(sys, "argv", [
        "retrain", "--manifest", manifest_path, "--osselot", str(dataset), "--legacy", "",
        "--osselot-corrections", "", "--regression", str(regression), "--extra", str(extra),
        "--out", str(out), "--entity-recognizer", str(entities), "--jobs", "1", "--folds", "2",
        "--model-seeds", "1", "--model-seed", "7", "--max-per-pattern", "0", "--config", json.dumps(cfg),
    ])
    rt.main()
    os.symlink(baseline.declutter_model_path, out / "declutter_model")
    candidate = SafaaAgent(model_dir=str(out))
    report = json.loads((out / "report.json").read_text())
    test = [r for r in rows if r["packages"] in held]
    scored = candidate.predict_with_scores([r["text"] for r in test])
    predictions = [int(s["prediction"] == "f") for s in scored]
    assert report["held_out"]["candidate"] == rt.metrics([r["label"] for r in test], predictions)
    assert report["held_out_silent"]["candidate"] == rt.silent(
        [r["label"] for r in test], predictions, [s["needs_review"] for s in scored], [1] * len(test))
    assert report["data"]["train"] == 6, "normalized held-out extra must never enter training"
    assert report["data"]["test_packages"] == sorted(held)
    assert candidate.metadata["model_seed"] == 7
    assert candidate.metadata["training_report_sha256"] == rt.sha256(out / "report.json")
    assert preprocessing_fingerprint(baseline.entity_recognizer_path) == before
    assert candidate.metadata["preprocessing_fingerprint"] != before
    # what a release needs: a contract model that decide() serves, and a report the gate can judge
    from safaa.Safaa import CONTRACT, LINEAR_MODEL_FILE
    assert candidate.metadata["contract"] == CONTRACT
    assert candidate.metadata["artifacts"] == {LINEAR_MODEL_FILE: rt.sha256(out / LINEAR_MODEL_FILE)}
    assert candidate.metadata["regression"]["evaluation"] == "decide"
    assert report["regression"]["cases"] == 2
    decided = candidate.decide(["Copyright 2021 Bob Roe", "copyright notice, this list of conditions"])
    assert all(d["is_copyright"] in ("t", "f") and isinstance(d["needs_review"], bool) for d in decided)
    passed, reasons = tr.gate(report, 0.0)
    assert isinstance(passed, bool) and passed == (not reasons)


def test_ci_opens_no_pull_request_when_tests_fail_with_the_candidate(tmp_path, monkeypatch):
    """A PR opened with GITHUB_TOKEN runs no workflow, so the release job tests the model itself."""
    better = rt.metrics([0, 0, 1], [0, 0, 1])
    worse = rt.metrics([0, 0, 1], [1, 0, 1])
    (tmp_path / "report.json").write_text(json.dumps({
        "held_out": {"candidate": better, "shipped": worse}, "regression": {"newly_failed": []},
    }))
    for env, value in (("GITHUB_ACTIONS", "true"), ("GITHUB_TOKEN", "t"), ("GITHUB_REPOSITORY", "o/r")):
        monkeypatch.setenv(env, value)
    runs = []

    def run(cmd, *args, **kwargs):
        runs.append(cmd)
        return type("Done", (), {"returncode": 1 if "pytest" in cmd else 0})()

    monkeypatch.setattr(tr.subprocess, "run", run)
    monkeypatch.setattr(tr.shutil, "copy2", lambda *args: None)
    monkeypatch.setattr(tr, "create_branch_and_push", lambda *a: pytest.fail("no branch for an untested model"))
    monkeypatch.setattr(tr, "create_pull_request", lambda *a, **k: pytest.fail("no PR for an untested model"))
    monkeypatch.setattr(sys, "argv", ["train_and_release", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        tr.main()
    assert error.value.code == 1 and any("pytest" in c for c in runs)
