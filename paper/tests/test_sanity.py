"""The sanity checks' building blocks: erasing a set of patches matches the WAYS operator patch by patch,
and the re-initialisation is seeded."""
import numpy as np
import torch

from paper.study import sanity
from ways.erasure import PatchGrid, erase


def test_one_patch_sets_match_the_ways_operator():
    rng = np.random.default_rng(0)
    wav = torch.as_tensor(rng.normal(0, 0.1, 16000).astype(np.float32))
    grid = PatchGrid(len(wav))
    pats = grid.patches()[:3]
    ours = sanity.erase_sets(wav, grid, [[p] for p in pats])
    ref = erase(wav, grid, pats)
    assert torch.allclose(ours, ref, atol=1e-6)
    both = sanity.erase_sets(wav, grid, [pats[:2]])[0]
    assert not torch.allclose(both, ref[0], atol=1e-4)


def test_reinit_is_seeded():
    a, b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    sanity._reinit(a, torch.Generator().manual_seed(1))
    sanity._reinit(b, torch.Generator().manual_seed(1))
    assert torch.equal(a.weight, b.weight) and float(a.weight.abs().max()) <= 0.04 and float(a.bias.abs().max()) == 0.0
