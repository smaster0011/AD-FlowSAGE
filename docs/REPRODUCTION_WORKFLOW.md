# Reproduction workflow

1. Install the package with `pip install -e .` and run `pytest`.
2. Run the synthetic package quickstart documented in the root README.
3. Run `scripts/build_canonical_reference.py` to rebuild the canonical subset from official CC0 Figshare data.
4. Run `scripts/reconstruct_splits.py` to verify all 20 SOURCE/NODE positive train-validation split files.

The full manuscript training grid and candidate inference require the separately controlled manuscript inputs and substantial compute. They are outside this bounded release check. The software repository contains the current train-validation route and does not include an outer-test route.
