"""The benchmark plan: a speaker split balanced by sex with no overlap, blocks that do not share an
utterance, and conditions dealt evenly within each split. Needs LibriSpeech test-clean in
experiments/cache (see docs/reproducibility.md)."""
from collections import Counter

import pytest

from paper.study import bench
from paper.study.common import LIBRISPEECH

pytestmark = pytest.mark.skipif(not (LIBRISPEECH / "test-clean").exists(), reason="LibriSpeech test-clean not available")


def test_the_split_is_by_speaker_and_balanced_by_sex():
    split = bench.split_speakers()
    assert len(split) == 40
    counts = Counter(split.values())
    assert counts == {("dev", "F"): 10, ("dev", "M"): 10, ("test", "F"): 10, ("test", "M"): 10}
    assert split == bench.split_speakers()


def test_blocks_share_no_utterance_and_conditions_are_dealt_evenly():
    rows = bench.plan()
    uids = [u[0] for r in rows for u in r["utts"]]
    assert len(uids) == len(set(uids))
    for split in ("dev", "test"):
        c = Counter((r["pause_s"], r["fill"]) for r in rows if r["split"] == split)
        assert len(c) == len(bench.PAUSES) * len(bench.FILLS)
        assert max(c.values()) - min(c.values()) <= 1
        assert {r["speaker"] for r in rows if r["split"] == split}.isdisjoint({r["speaker"] for r in rows if r["split"] != split})
