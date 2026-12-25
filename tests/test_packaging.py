"""What PyPI needs from the package metadata, checked from the files themselves."""
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
META = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_no_direct_url_dependency_anywhere():
    deps = list(META["dependencies"]) + [d for extra in META.get("optional-dependencies", {}).values() for d in extra]
    assert not [d for d in deps if "@" in d or "://" in d], "PyPI refuses a direct URL dependency, in extras too"


def test_every_library_dependency_has_a_range():
    from packaging.requirements import Requirement

    for d in META["dependencies"]:
        ops = {s.operator for s in Requirement(d).specifier}
        assert ">=" in ops and "<" in ops, d


def test_one_version_everywhere():
    import ways

    v = META["version"]
    assert ways.__version__ == v
    assert re.search(rf"^version: {re.escape(v)}$", (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M)
    first = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M).group(1)
    assert first == v


def test_the_aadd_pin_in_the_message_is_the_one_in_requirements():
    from ways.quality import AADD_REQUIREMENT

    lines = [ln.split("#")[0].strip() for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    assert AADD_REQUIREMENT in lines


def test_missing_aadd_says_how_to_install_it(monkeypatch):
    import builtins

    from ways.quality import AADD_REQUIREMENT, MissingAADD, Quality

    real = builtins.__import__

    def no_aadd(name, *a, **kw):
        if name == "aadd" or name.startswith("aadd."):
            raise ImportError("No module named 'aadd'")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_aadd)
    with pytest.raises(MissingAADD, match=re.escape(AADD_REQUIREMENT)):
        Quality()


def test_the_pypi_description_links_only_absolute_urls():
    text = (ROOT / META["readme"]).read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    assert targets and all(t.startswith("https://") for t in targets), [t for t in targets if not t.startswith("https://")]
