# SPDX-FileCopyrightText: © 2026 Fossology contributors
# SPDX-License-Identifier: LGPL-2.1-only
"""SafaaAgent with the shipped models: the FOSSology contract, declutter and regressions."""

import csv
import json
import os
import re

import pandas as pd
import pytest

from safaa.Safaa import METADATA_FILE, PREPROCESSING_VERSION, SafaaAgent, context_dependent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOILERPLATE = {"copyright", "copyrights", "c", "all", "rights", "right", "reserved", "the", "by", "and", "of"}


@pytest.fixture(scope="module")
def agent():
    return SafaaAgent()


@pytest.fixture(scope="module")
def cases():
    with open(os.path.join(ROOT, "datasets", "regression_cases.csv"), encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if not context_dependent(r["text"])]


def test_decide_is_fossologys_contract(agent):
    texts = ["Copyright (c) 2019 Jane Doe. All rights reserved.", "copyright notice, this list of conditions",
             "Copyright (C) YEAR Free Software Foundation, Inc."]
    decided = agent.decide(texts)
    assert [d["is_copyright"] for d in decided] == ["t", "f", "t"]
    assert decided[0]["decluttered_content"] == "Copyright (c) 2019 Jane Doe."
    assert decided[1]["decluttered_content"] == ""                      # deactivated, text untouched
    assert decided[2]["needs_review"] and decided[2]["decluttered_content"] == ""   # kept, unedited
    assert [d["is_copyright"] for d in agent.decide(texts, clutter=False)] == ["t", "f", "t"]
    assert all(d["decluttered_content"] == "" for d in agent.decide(texts, clutter=False))


def test_contract_model_requires_artifact_checksums(tmp_path):
    src = os.path.dirname(SafaaAgent().vectorizer_path)
    for name in os.listdir(src):
        if not name.startswith("__") and name != METADATA_FILE:
            os.symlink(os.path.join(src, name), tmp_path / name)
    with open(os.path.join(src, METADATA_FILE), encoding="utf-8") as fh:
        meta = json.load(fh)
    meta["contract"] = 1
    meta.pop("artifacts", None)
    (tmp_path / METADATA_FILE).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="checksum missing"):
        SafaaAgent(model_dir=str(tmp_path))


def require_or_skip(agent, present, what):
    """A contract model must carry its evidence; only a legacy model may lack it."""
    if not present:
        assert agent.metadata.get("contract") is None, "contract model without %s" % what
        pytest.skip("legacy model without %s" % what)


def test_contract_model_carries_its_evidence(agent):
    meta = agent.metadata
    require_or_skip(agent, meta.get("contract") is not None, "a contract")
    for key in ("preprocessing_version", "preprocessing_fingerprint", "calibration", "review_band", "artifacts",
                "held_out", "seed", "regression", "data"):
        assert meta.get(key), "contract model without %s" % key
    assert meta["regression"].get("evaluation") == "decide"
    for key in ("legacy_sha256", "corrections_sha256", "osselot_sha256", "osselot_corrections_sha256",
                "test_packages", "max_per_pattern"):
        assert key in meta["data"], "contract model without data.%s" % key


def test_training_data_is_what_the_model_was_trained_on(agent):
    """Changing a training input without retraining fails here, not silently at the next release."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from retrain_false_positive_detector import load_manifest, sha256, training_csvs

    data = agent.metadata.get("data", {})
    require_or_skip(agent, bool(data), "recorded training data")
    files = {"legacy_sha256": "false_positive_detection_dataset.csv",
             "corrections_sha256": "false_positive_detection_corrections.csv",
             "osselot_sha256": "osselot_dataset.csv", "osselot_corrections_sha256": "osselot_corrections.csv"}
    for key, name in files.items():
        if data.get(key):
            assert sha256(os.path.join(ROOT, "datasets", name)) == data[key], "%s changed; retrain" % name
    manifest = os.path.join(ROOT, "datasets", "training_manifest.json")
    assert sorted(load_manifest(manifest)["test_packages"]) == sorted(data["test_packages"])
    assert sorted(sha256(p) for p in training_csvs(manifest)) == sorted(data.get("extra", {}).values())


def test_fossology_contract(agent):
    """src/decider/agent/copyrightDeactivationClutterRemovalScript.py, call for call."""
    df = pd.DataFrame({"content": ["Copyright (c) 2019 Jane Doe", "copyright notice, this list of conditions"]})
    df["is_copyright"] = agent.predict(df["content"], 0.5)
    assert list(df["is_copyright"]) == ["t", "f"]
    df["decluttered_content"] = agent.declutter(df["content"], df["is_copyright"])
    assert df["decluttered_content"][0].startswith("Copyright (c) 2019 Jane Doe")
    assert df["decluttered_content"][1] == ""


def test_predict_with_scores(agent):
    texts = ["Copyright (c) 2019 Jane Doe", "Copyright (C) YEAR Free Software Foundation"]
    out = agent.predict_with_scores(texts)
    assert [o["prediction"] for o in out] == agent.predict(texts)
    assert out[1]["needs_review"], "a placeholder year beside a real holder needs the file to decide"
    if agent.metadata.get("calibration"):
        assert all(0.0 <= o["false_positive_probability"] <= 1.0 for o in out)


def test_threshold_moves_decisions_when_calibrated(agent):
    require_or_skip(agent, agent.metadata.get("calibration"), "calibration")
    texts = ["Copyright (c) 2019 Jane Doe", "copyright notice, this list of conditions"]
    assert agent.predict(texts, 0.0) == ["f", "f"]
    assert agent.predict(texts, 1.0) == ["t", "t"]


def test_regression_cases(agent, cases):
    """decide() gets every hand-verified case right or leaves it to a reviewer, except recorded known failures."""
    decided = agent.decide([c["text"] for c in cases], clutter=False)
    failed = {c["text"] for c, d in zip(cases, decided)
              if (d["is_copyright"] == "f") != (c["label"] == "1") and not d["needs_review"]}
    known = set(agent.metadata.get("regression", {}).get("known_failures", []))
    assert failed <= known, "newly failing: %s" % sorted(failed - known)


def test_model_reproduces_its_recorded_results(agent):
    """The shipped model reproduces its recorded held-out results with this preprocessing."""
    held = agent.metadata.get("held_out")
    osselot = os.path.join(ROOT, "datasets", "osselot_dataset.csv")
    require_or_skip(agent, held, "recorded held-out results")
    assert os.path.exists(osselot), "OSSelot dataset missing"
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from retrain_false_positive_detector import apply_corrections, cap_patterns, sha256

    meta = agent.metadata
    osl = pd.read_csv(osselot, keep_default_na=False)
    osl["label"] = osl["label"].astype(int)
    pkgs = osl["packages"].str.split(";")
    test_pkgs = set(meta["data"]["test_packages"])
    assert sha256(osselot) == meta["data"]["osselot_sha256"]
    corrections = os.path.join(ROOT, "datasets", "osselot_corrections.csv")
    if meta["data"].get("osselot_corrections_sha256"):
        assert sha256(corrections) == meta["data"]["osselot_corrections_sha256"]
        osl, _ = apply_corrections(osl, corrections)
        pkgs = osl["packages"].str.split(";")
    test = osl[pkgs.apply(lambda ps: any(p in test_pkgs for p in ps)) & ~osl["text"].map(context_dependent)]
    test, _ = cap_patterns(test, meta["data"]["max_per_pattern"], meta["seed"])
    predicted = agent.predict(test["text"].tolist())
    real_rejected = sum(1 for p, y in zip(predicted, test["label"]) if y == 0 and p == "f")
    noise_missed = sum(1 for p, y in zip(predicted, test["label"]) if y == 1 and p == "t")
    assert (real_rejected, noise_missed) == (held["real_rejected"], held["noise_missed"])


def test_declutter_never_loses_a_copyright(agent, cases):
    """A statement predicted real comes back non-empty with its holder."""
    real = [c["text"] for c in cases if c["label"] == "0"]
    for text, out in zip(real, agent.declutter(real, ["t"] * len(real))):
        want = {w for w in re.findall(r"\w+", text.lower()) if w not in BOILERPLATE and not w.isdigit()}
        assert out.strip(), "emptied: %r" % text
        assert want & {w for w in re.findall(r"\w+", out.lower())}, "holder lost: %r -> %r" % (text, out)


@pytest.mark.parametrize("text,kept", [
    ("Copyright (c) 2023 Vestas Wind Systems A/S", "A/S"),
    ("Copyright (c) 2018 Nordic Semiconductor ASA", "ASA"),
    ("2007 - 2013, Nicolas François", "Nicolas François"),
    ("Copyright 2009, VMware, Inc. All Rights Reserved.", "VMware"),
])
def test_declutter_keeps_holder_and_legal_form(agent, text, kept):
    assert kept in agent.declutter([text], ["t"])[0]


@pytest.mark.parametrize("text,expected", [
    ("Copyright (C) 2003-2010 Frederico Caldeira Knabben</copyright",
     "Copyright (C) 2003-2010 Frederico Caldeira Knabben"),
    ("Copyright (c) 2010 Foo Inc.</p><br />", "Copyright (c) 2010 Foo Inc."),
    ("Copyright (c) 2007, Rick Root <rick@webworksllc.com>", "Copyright (c) 2007, Rick Root <rick@webworksllc.com>"),
    ("Copyright 2019 Foo <http://foo.org>", "Copyright 2019 Foo <http://foo.org>"),
    ("Copyright 2003-2010 <a href=", "Copyright 2003-2010 <a href="),  # stripping would leave no holder
])
def test_markup_after_a_statement(agent, text, expected):
    assert agent.declutter([text], ["t"])[0] == expected


@pytest.mark.parametrize("text,expected", [
    # XML fields: only the field holding the statement
    ('copyright>Copyright (C) 2003-2010 Frederico Caldeira Knabben</copyright> initialWindow> content>_samples/a.html'
     '</content> title>FCKeditor AIR Sample</title>', "Copyright (C) 2003-2010 Frederico Caldeira Knabben"),
    ('Copyright &copy; 2003-2010 <a href="#" onclick="SendEMail();">Frederico Caldeira Knabben</a> td> td align="c">',
     "Copyright © 2003-2010 Frederico Caldeira Knabben"),                       # holder in the link text
    # a postal address is clutter
    ("Copyright (C) 1989, 1991 Free Software Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110 USA",
     "Copyright (C) 1989, 1991 Free Software Foundation, Inc."),
    ("Copyright 2008-2009 Peter Krefting E<lt>peter@softwolves.pp.se>",
     "Copyright 2008-2009 Peter Krefting <peter@softwolves.pp.se>"),            # Perl POD escape
    ("copyright><year>1998-2001</year> <holder>Jason Gunthorpe</holder></copyright>",
     "Copyright 1998-2001 Jason Gunthorpe"),                                     # DocBook
    ("Copyright (c) 2024 Ambiq Micro Inc. <www.ambiq.com>", "Copyright (c) 2024 Ambiq Micro Inc. <www.ambiq.com>"),
    ("Copyright (c) 2024 Jeferson Fernando <jeferson.santos@edge.ufal.br>",
     "Copyright (c) 2024 Jeferson Fernando <jeferson.santos@edge.ufal.br>"),
    ("Copyright 2002 Square Inc.", "Copyright 2002 Square Inc."),              # a year is not a house number
])
def test_declutter_markup_and_addresses(agent, text, expected):
    assert agent.declutter([text], ["t"])[0] == expected


def test_declutter_drops_false_positives(agent):
    assert agent.declutter(["Copyright (c) 2019 Jane Doe"], ["f"]) == [""]


def test_model_newer_than_code_is_refused(tmp_path):
    src = os.path.dirname(SafaaAgent().vectorizer_path)
    for name in os.listdir(src):
        if not name.startswith("__"):
            os.symlink(os.path.join(src, name), tmp_path / name)
    meta = tmp_path / METADATA_FILE
    if meta.exists():
        meta.unlink()
    meta.write_text(json.dumps({"preprocessing_version": PREPROCESSING_VERSION + 1}))
    with pytest.raises(ValueError, match="Upgrade safaa"):
        SafaaAgent(model_dir=str(tmp_path))


def test_move_files_replaces_instead_of_nesting(tmp_path):
    src, dst = tmp_path / "src" / "ner", tmp_path / "dst" / "ner"
    src.mkdir(parents=True)
    dst.mkdir(parents=True)
    (src / "model").write_text("new")
    (dst / "model").write_text("old")
    SafaaAgent._move_files(None, str(tmp_path / "src"), str(tmp_path / "dst"))
    assert (dst / "model").read_text() == "new"
    assert not (dst / "ner").exists()


def test_any_iterable_of_statements(agent):
    statements = ("Copyright 2020 Jane Doe", "copyright notice, this list of conditions")
    assert agent.predict(statements) == agent.predict(list(statements)) == agent.predict(s for s in statements)
    with pytest.raises(TypeError):
        agent.predict("Copyright 2020 Jane Doe")          # a string is not a list of statements


def test_declutter_refuses_mismatched_predictions(agent):
    with pytest.raises(ValueError):
        agent.declutter(["Copyright 2020 Jane Doe", "Copyright 2021 John Roe"], ["t"])


def test_markup_without_a_copyright_element_is_not_made_a_statement():
    assert SafaaAgent._demarkup("<p>Jane Doe</p><p>2020</p>") == "Jane Doe 2020"
    assert SafaaAgent._demarkup("<copyright><year>1998</year><holder>Jason</holder></copyright>") \
        == "Copyright 1998 Jason"


def test_patterns_run_in_linear_time():
    import time
    import safaa.Safaa as S
    long_text = "copyright\"" + " " * 20000 + "x"
    started = time.time()
    S.CODE_LABEL_RE.search(long_text)
    assert time.time() - started < 0.5


def test_incremental_training_drops_released_calibration(tmp_path):
    agent = SafaaAgent()
    require_or_skip(agent, agent.metadata.get("calibration"), "calibration")
    agent.train_false_positive_detector_model(["Copyright 2020 Jane Doe", "copyright notice, this list"], [0, 1])
    assert "calibration" not in agent.metadata and "held_out" not in agent.metadata
    assert agent.metadata["updated_incrementally"]
    agent.save(str(tmp_path))
    saved = json.loads((tmp_path / METADATA_FILE).read_text())
    assert "calibration" not in saved and saved["preprocessing_version"] == agent.preprocessing_version


def test_model_with_another_preprocessing_fingerprint_is_refused(tmp_path):
    src = os.path.dirname(SafaaAgent().vectorizer_path)
    for name in os.listdir(src):
        if not name.startswith("__") and name != METADATA_FILE:
            os.symlink(os.path.join(src, name), tmp_path / name)
    shipped = os.path.join(src, METADATA_FILE)
    with open(shipped, encoding="utf-8") as fh:
        meta = json.load(fh)
    meta["preprocessing_version"] = PREPROCESSING_VERSION
    meta["preprocessing_fingerprint"] = "v%d:0000000000000000" % PREPROCESSING_VERSION
    (tmp_path / METADATA_FILE).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Retrain the detector"):
        SafaaAgent(model_dir=str(tmp_path))


@pytest.mark.parametrize("text,expected", [
    # troff escapes in man pages, single or doubled as in C strings
    ("Copyright \\(co 2009 Red Hat, Inc.", "Copyright © 2009 Red Hat, Inc."),
    ("Copyright \\\\(co 2004 Robert M. Love.", "Copyright © 2004 Robert M. Love."),
    ("Copyright (C) 1992\\-2024 The University of Delaware", "Copyright (C) 1992-2024 The University of Delaware"),
    ("Copyright © 2009-2016 Inria\\&", "Copyright © 2009-2016 Inria"),
    ("Copyright \\fBGNU\\fP Project", "Copyright GNU Project"),
    # m4 comment words in autoconf files
    ("Copyright © 2004-2008 High Performance Computing Center Stuttgart, dnl University of Stuttgart",
     "Copyright © 2004-2008 High Performance Computing Center Stuttgart, University of Stuttgart"),
    ("Copyright (C) 2001-2020 Free Software Foundation, dnl Inc.",
     "Copyright (C) 2001-2020 Free Software Foundation, Inc."),
    # kept: author credits (reviewers keep them), "$dnl" in code
    ("Copyright (C) 2010-2021 Free Software Foundation, Inc. Written by Peter Rosin <peda@lysator.liu.se>.",
     "Copyright (C) 2010-2021 Free Software Foundation, Inc. Written by Peter Rosin <peda@lysator.liu.se>."),
    ("Copyright 2019 $dnl variable Holder", "Copyright 2019 $dnl variable Holder"),
])
def test_declutter_source_format_noise(agent, text, expected):
    assert agent.declutter([text], ["t"])[0] == expected


def test_troff_zero_width_space_spares_entities():
    assert SafaaAgent._desource("za\\&#353;tita") == "za\\&#353;tita"


@pytest.mark.parametrize("text,expected", [
    ("Copyright 1998,1999 Heiko Eissfeldt */ if 4 == SIZEOF_LONG_INT define UINT4 long",
     "Copyright 1998,1999 Heiko Eissfeldt"),
    ("Copyright 1994,2000-2002 J. Schilling*/", "Copyright 1994,2000-2002 J. Schilling"),
    # the holder is only after the comment close: nothing is cut
    ('copyright */ define ARES_COPYRIGHT "2004 - 2024 Daniel Stenberg"',
     'copyright */ define ARES_COPYRIGHT "2004 - 2024 Daniel Stenberg"'),
    ("Copyright 2019 Jane Doe", "Copyright 2019 Jane Doe"),
])
def test_cut_at_comment_close(text, expected):
    from safaa.Safaa import cut_at_comment_close
    assert cut_at_comment_close(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Copyright -> 2004", True), ("Copyright + 2001", True), ("Copyright (c) 1998-2003", True),
    ("Copyright (c) 2003 Jane", False), ("Copyright (C) 2003 (Acme)", False), ("Copyright 2019 Jane Doe */ x", False),
])
def test_holderless(text, expected):
    from safaa.Safaa import holderless
    assert holderless(text) is expected


def test_needs_review_rule():
    from safaa.Safaa import needs_review
    assert needs_review("Copyright 2019 Jane Doe", rejected=False, uncertain=True)
    assert not needs_review("Copyright 2019 Jane Doe", rejected=False, uncertain=False)
    assert needs_review("Copyright -> 2004", rejected=False, uncertain=False)          # accepted, names nobody
    assert not needs_review("Copyright -> 2004", rejected=True, uncertain=False)       # rejected noise stays rejected
    assert needs_review("Copyright 1998 X */ code", rejected=True, uncertain=False, rejected_if_cut=False)
    assert not needs_review("Copyright 1998 X */ code", rejected=True, uncertain=False, rejected_if_cut=True)


def test_statement_rejected_only_for_code_after_its_comment_is_reviewed(agent):
    """cdrkit mytype.h: the notice is real, the code after "*/" is not part of it."""
    text = "Copyright 1998,1999 Heiko Eissfeldt */ if 4 == SIZEOF_LONG_INT define UINT4 long unsigned int define UINT"
    scored = agent.predict_with_scores([text])[0]
    assert scored["prediction"] == "t" or scored["needs_review"]
    assert agent.declutter([text], ["t"])[0] == "Copyright 1998,1999 Heiko Eissfeldt"


@pytest.mark.parametrize("text,expected", [
    ("Copyright (C) 1987, 1995-2006 Joerg Schilling\\n", "Copyright (C) 1987, 1995-2006 Joerg Schilling"),
    ("Copyright 1999-2006 by J\\(:org Schilling", "Copyright 1999-2006 by Jörg Schilling"),
    ("Copyright 1998 J. Schilling)", "Copyright 1998 J. Schilling"),
    ("Copyright 1998-2004 Heiko Eissfeldt */ Global Variables */", "Copyright 1998-2004 Heiko Eissfeldt"),
    ("Copyright (c) 2018 Steven Benner (http://stevenbenner.com/).",
     "Copyright (c) 2018 Steven Benner (http://stevenbenner.com/)."),               # balanced brackets kept
])
def test_declutter_cdrkit_clutter(agent, text, expected):
    assert agent.declutter([text], ["t"])[0] == expected


@pytest.mark.parametrize("text,expected", [
    ("Copyright 2026, Internet Systems Consortium End of generated man page.",
     "Copyright 2026, Internet Systems Consortium"),
    ("Copyright 2019 End of Days Productions", "Copyright 2019 End of Days Productions"),      # a holder's name
])
def test_declutter_end_of_generated_text(agent, text, expected):
    assert agent.declutter([text], ["t"])[0] == expected


@pytest.mark.parametrize("text,expected", [
    ("(c) Chris Veness 2014-2019 / MIT Licence https://github.com/chrisveness/latlon-geohash",
     "(c) Chris Veness 2014-2019"),
    ("Copyright 2019 Jane Doe - Apache 2.0", "Copyright 2019 Jane Doe"),
    ("Copyright 2019 Jane Doe / BSD-3-Clause", "Copyright 2019 Jane Doe"),
    ("Copyright (c) 2010 - MIT", "Copyright (c) 2010 - MIT"),                   # MIT is the holder
    ("Copyright 2015 Foo - GPL Team Members", "Copyright 2015 Foo - GPL Team Members"),
])
def test_declutter_licence_name_after_statement(agent, text, expected):
    assert agent.declutter([text], ["t"])[0] == expected


@pytest.mark.parametrize("text", [
    "<p>Copyright 2020 Jane Doe</p><p>Copyright 2021 John Roe</p>",
    "Copyright 2020 Jane Doe <jane@example.org>\nCopyright 2021 John Roe",
    "Copyright 2020 Jane Doe<br>John Roe",
    "Copyright 2020\nJane Doe\nJohn Roe",
    "Copyright 2020 Jane Doe */ /* Copyright 2021 John Roe",
    "Copyright 2020 Jane Doe / MIT Licence; Copyright 2021 John Roe",
    "Copyright 2020 Jane Doe, 51 Franklin Street. Copyright 2021 John Roe",
])
def test_declutter_preserves_every_holder(agent, text):
    cleaned = agent.declutter([text], ["t"])[0]
    assert "Jane Doe" in cleaned and "John Roe" in cleaned


@pytest.mark.parametrize("text,kept", [
    # holders after the main one, which a learned span cut on held-out OSSelot data
    ("Copyright (C) 2008-2023 by David Turner, Robert Wilhelm, Werner Lemberg, and suzuki toshiya.", "suzuki toshiya"),
    ("Copyright (C) 2015 Ludwig Knüpfer <ludwig.knuepfer@fu-berlin.de>, Kaspar Schleiser <kaspar@schleiser.de> "
     "ELL-i open source co-operative", "ELL-i open source co-operative"),
    ("Copyright (C) 2020 Deutsches Zentrum für Luft- und Raumfahrt e.V. (DLR)", "(DLR)"),
    # credits inside licence text that is cut away
    ("Copyright (C) 1993-2022 Free Software Foundation, Inc. This file is part of the GNU C Library. "
     "Contributed by Paul Eggert <eggert@twinsun.com>.", "Contributed by Paul Eggert <eggert@twinsun.com>."),
    ("Copyright (C) 1991-2025 Free Software Foundation, Inc. This file is part of the GNU C Library. "
     "Written by Douglas C. Schmidt (schmidt@ics.uci.edu).", "Written by Douglas C. Schmidt (schmidt@ics.uci.edu)."),
    ("Copyright (C) 2014 Free Software Foundation, Inc. This file is distributed under the same license as the "
     "procps-ng package. Jakub Bogusz <qboosh@pld-linux.org>, 2014-2023.",
     "Jakub Bogusz <qboosh@pld-linux.org>, 2014-2023."),
])
def test_declutter_keeps_every_holder_and_credit(agent, text, kept):
    out = agent.declutter([text], ["t"])[0]
    assert kept in out and "distributed under" not in out and "part of the GNU" not in out


def test_long_findings_are_preserved_and_reviewed(agent):
    from safaa.Safaa import MAX_STATEMENT_CHARS
    text = "copyright notice, this list of conditions " * 110 + "Copyright 2021 John Roe"
    assert len(text) > MAX_STATEMENT_CHARS
    assert agent.preprocess_data([text]) == agent.preprocess_data([text[:MAX_STATEMENT_CHARS]])
    assert agent.predict([text], threshold=0) == ["t"]
    scored = agent.predict_with_scores([text], threshold=0)[0]
    assert scored == {"prediction": "t", "false_positive_probability": None, "needs_review": True}
    assert agent.declutter([text], ["t"]) == [text]
    assert agent.declutter([text], ["f"]) == [text]


def test_empty_predictions(agent):
    assert agent.predict([]) == []
    assert agent.predict_with_scores([]) == []
    assert agent.declutter([], []) == []


def test_numpy_comment_cut_flag_matches_python_boolean():
    import numpy as np
    from safaa.Safaa import needs_review
    assert needs_review("Copyright 2020 Jane Doe */ code", True, False, np.bool_(False))


def test_entity_training_cannot_overwrite_its_baseline(agent):
    with pytest.raises(ValueError, match="separate output_dir"):
        agent.train_ner_model("train.spacy", "dev.spacy")


@pytest.mark.parametrize("declutter", [False, True])
def test_export_clears_dataset_paths_after_training(agent, tmp_path, monkeypatch, declutter):
    from pathlib import Path
    import spacy
    import safaa.Safaa as module

    train, dev = str(tmp_path / "train.spacy"), str(tmp_path / "dev.spacy")
    (tmp_path / "train.cfg").write_text('[paths]\ntrain = ""\ndev = ""\n')

    def train_model(cmd, check):
        config = spacy.util.load_config(cmd[4])
        assert check and config["paths"] == {"train": train, "dev": dev}
        model = spacy.blank("en")
        model.config["paths"].update(config["paths"])
        Path(cmd[-1]).mkdir()
        model.to_disk(Path(cmd[-1]) / "model-best")

    monkeypatch.setattr(module.subprocess, "run", train_model)
    output = tmp_path / "models"
    agent.train_ner_model(
        train, dev, declutter_model=declutter, config_path=str(tmp_path), output_dir=str(output),
    )
    exported = output / ("declutter_model" if declutter else "entity_recognizer")
    config = spacy.util.load_config(exported / "config.cfg")
    assert config["paths"]["train"] is None and config["paths"]["dev"] is None
    assert spacy.load(exported)("Copyright 2020 Jane Doe").text == "Copyright 2020 Jane Doe"


def test_legacy_pickles_checked_before_unpickling(tmp_path, monkeypatch):
    import safaa.Safaa as module
    name = "false_positive_detection_model_sgd.pkl"
    (tmp_path / name).write_bytes(b"damaged")
    (tmp_path / METADATA_FILE).write_text(json.dumps({"artifacts": {name: "0" * 64}}))
    monkeypatch.setattr(module, "load", lambda path: pytest.fail("must not load corrupted model"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        SafaaAgent(model_dir=str(tmp_path))


def test_declutter_benchmark(agent):
    """Held-out OSSelot findings and the statements reviewers kept: no change may do worse."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from retrain_declutter import score

    with open(os.path.join(ROOT, "datasets", "declutter_benchmark.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    result = score(agent, rows)
    assert result["lost"] <= 112, result
    assert result["junk_per_statement"] <= 0.5706, result
    assert result["exact"] >= 0.9254, result


def test_lone_surrogate_does_not_fail_the_batch(agent):
    """JSON such as "\\ud800" decodes to a lone surrogate, which spaCy cannot encode."""
    decided = agent.decide(["Copyright 2020 \ud800 Jane Doe", "Copyright 2021 Bob Roe"])
    assert [d["is_copyright"] for d in decided] == ["t", "t"]
    assert agent.predict_with_scores(["\udfff"])[0]["prediction"] in ("t", "f")


def test_each_distinct_statement_is_scored_once(agent, monkeypatch):
    texts = ["Copyright 2020 Jane Doe", "copyright notice, this list of conditions"] * 50
    seen = []
    original = agent._predict_with_scores_distinct
    monkeypatch.setattr(agent, "_predict_with_scores_distinct",
                        lambda data, t: seen.append(len(data)) or original(data, t))
    decided = agent.decide(texts)
    assert seen == [2]
    assert decided == decided[:2] * 50
    decided[0]["is_copyright"] = "changed"                 # occurrences do not share one result object
    assert decided[2]["is_copyright"] == "t"
