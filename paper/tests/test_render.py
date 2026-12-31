"""The draft renderer: a citation becomes its value, the ledger records where it came from, a typed number
is reported, and a citation that does not resolve stops the render."""
import json

import pytest

from paper.study import render


@pytest.fixture
def tmp_paper(tmp_path, monkeypatch):
    res = tmp_path / "results"
    res.mkdir()
    (res / "t.json").write_text(json.dumps({"models": {"m": {"auroc": 0.91234, "ci": [0.8, 0.95]}}}, indent=1))
    monkeypatch.setattr(render, "RESULTS", res)
    monkeypatch.setattr(render, "PAPER", tmp_path)
    return tmp_path


def test_citations_render_and_the_ledger_points_at_the_file(tmp_paper):
    (tmp_paper / "draft.src.md").write_text("# 1 Results\n\nAUROC {{t.json:models.m.auroc|.3f}} "
                                            "[{{t.json:models.m.ci.0|.2f}}, {{t.json:models.m.ci.1|.2f}}] for whisper-large-v3.\n")
    rows, stray = render.render()
    assert (tmp_paper / "draft.md").read_text().splitlines()[2] == "AUROC 0.912 [0.80, 0.95] for whisper-large-v3."
    assert [r["text"] for r in rows] == ["0.912", "0.80", "0.95"] and rows[0]["file_line"] == 4 and not stray
    assert "models.m.auroc" in (tmp_paper / "claims_ledger.md").read_text()


def test_a_typed_number_is_reported_and_a_bad_citation_stops(tmp_paper):
    (tmp_paper / "draft.src.md").write_text("The AUROC was 0.91 on 192 recordings.\n")
    _, stray = render.render()
    assert len(stray) == 1
    (tmp_paper / "draft.src.md").write_text("{{t.json:models.x.auroc|.3f}}\n")
    with pytest.raises(KeyError):
        render.render()


def test_maths_and_the_reference_list_are_not_typed_numbers(tmp_paper):
    (tmp_paper / "draft.src.md").write_text("Shapley weights $|T|!(2-|T|)!/3!$ for Qwen3-4B.\n\n$$\nI_{ij} = 1/2\n$$\n\n"
                                            "## References\n\n[1] Shapley, L. S. 1953. pp. 307-317.\n")
    _, stray = render.render()
    assert not stray
