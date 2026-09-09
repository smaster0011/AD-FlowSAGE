# Known limitations and reproduction scope

1. The quickstart validates the public architecture and loss path on synthetic data; it does not reproduce the manuscript-scale training grid.
2. Full fold-by-seed training and 418,488-candidate rescoring require substantial compute and controlled manuscript inputs.
3. Rights-restricted feature matrices, low-pH values, formal checkpoints, predictions, and network outputs are not included in this software repository.
4. GCLink-adapted and GRANet-adapted implementations are not redistributed; their exact comparison protocol and frozen wrapper hashes are documented.

The current public route contains SOURCE/NODE training-validation splits and no independent outer-test assets.
