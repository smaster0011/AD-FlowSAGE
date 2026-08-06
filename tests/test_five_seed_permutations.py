import torch

from adflowsage.formal_portable.common import apply_frozen_permutation, sha256


def test_all_five_frozen_permutations_load_and_validate():
    source = torch.arange(2633 * 23, dtype=torch.float32).reshape(2633, 23)
    hashes = set()
    for seed in range(2024, 2029):
        permuted, manifest = apply_frozen_permutation(source, seed)
        assert permuted.shape == source.shape
        assert torch.equal(permuted.sort(dim=0).values, source.sort(dim=0).values)
        hashes.add(sha256(manifest))
    assert len(hashes) == 5
