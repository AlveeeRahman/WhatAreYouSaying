"""The pre-registered RQ2 tests and the Holm family on synthetic score files: a score built to carry the
label beats the covariates and surprisal, and the family adjusts the raw p-values of both questions."""
import json

import numpy as np
import pandas as pd

from paper.study import family, game, tables_rq2


def _scores(rng, n_items, words, signal):
    rows = []
    for i in range(n_items):
        y_answer = i % 2
        n_words = int(rng.integers(20, 60))
        for j in sorted(rng.choice(n_words, min(words, n_words), replace=False)):
            y = int(y_answer and rng.random() < 0.5)
            row = dict(item=f"it{i}", group=f"g{i // 2}", generator="x", y_answer=y_answer, word_index=int(j), n_words=n_words,
                       word="w", y=y, n_tokens=1, entropy=float(rng.random()))
            base = rng.normal(2.0, 0.5)
            for v in ("primary", "filler", "mask", "other"):
                for T in game.COALITIONS:
                    s = base + 3.0 * (len(T) < 3)
                    if "A" not in T:
                        s += 0.2 if (y if signal == "word" else y_answer) else 3.0
                    row[f"S_{v}_{game.name(T)}"] = float(s + rng.normal(0, 0.3))
            rows.append(row)
    return pd.DataFrame(rows)


def test_rq2_tests_and_family(tmp_path, monkeypatch):
    monkeypatch.setattr(tables_rq2, "RESULTS", tmp_path)
    monkeypatch.setattr(family, "RESULTS", tmp_path)
    monkeypatch.setattr(tables_rq2, "MODELS", ("m",))
    rng = np.random.default_rng(0)
    for split in ("dev", "test"):
        (tmp_path / "rq2" / split).mkdir(parents=True)
        _scores(rng, 60, 10, "word").to_csv(tmp_path / "rq2" / split / "scores__ragtruth__m.csv.gz", index=False)
        _scores(rng, 60, 10, "answer").to_csv(tmp_path / "rq2" / split / "scores__halueval__m.csv.gz", index=False)
    tables_rq2.fit_dev()
    rows = tables_rq2.tests("test", n_boot=200)
    assert [r["id"] for r in rows if r["variant"] == "primary"] == ["ragtruth/m/H4", "ragtruth/m/H5", "ragtruth/m/H6", "halueval/m/H6"]
    assert len(rows) == 16 and {r["variant"] for r in rows} == {"primary", "filler", "mask", "other"}
    for r in rows:
        assert r["statistic"] > 0.1 and r["p"] < 0.05 and r["ci"][0] > 0
    (tmp_path / "rq1" / "test").mkdir(parents=True)
    (tmp_path / "rq1" / "test" / "tests.json").write_text(json.dumps(dict(tests=[
        dict(model="w", cls="loop", test="H1", status="tested", statistic=0.0, ci=[0, 0], p=0.5),
        dict(model="w", cls="copy", test="H1", status="not testable")])))
    out = family.family("test")
    assert out["n_tested"] == 5 and out["n_holds"] == 4
    assert out["sensitivity"]["filler"] == dict(n_tested=4, n_holds=4, changed=[])
    held = {r["id"]: r.get("holds") for r in out["tests"]}
    assert held["rq1/w/loop/H1"] is False and held["rq1/w/copy/H1"] is None and held["rq2/halueval/m/H6"] is True


def test_family_flags_a_conclusion_that_changes_under_a_variant(tmp_path, monkeypatch):
    monkeypatch.setattr(family, "RESULTS", tmp_path)
    (tmp_path / "rq1" / "test").mkdir(parents=True)
    rows = [dict(model="w", cls="loop", test="H1", variant="primary", status="tested", statistic=0.1, ci=[0, 0.2], p=0.001),
            dict(model="w", cls="loop", test="H1", variant="noise", status="tested", statistic=0.0, ci=[-0.1, 0.1], p=0.4)]
    (tmp_path / "rq1" / "test" / "tests.json").write_text(json.dumps(dict(tests=rows)))
    out = family.family("test")
    assert out["n_holds"] == 1 and out["sensitivity"]["noise"]["changed"] == ["rq1/w/loop/H1@noise"]
