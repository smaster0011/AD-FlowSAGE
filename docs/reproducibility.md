# Reproducibility map

The bounded example uses the public package for feature loading, ordered support, protected-pair filtering, training-positive backbone construction, per-source augmentation, receiver-centered propagation, refinement, antisymmetric direction comparison, combined training loss, and directed-confidence output. It is fully synthetic and CPU-sized.

Manuscript-scale configurations use Top-25 augmentation and one propagation step for Full435. Training uses Adam, learning rate 0.001, weight decay 0.0005, gradient clipping at 1.0, 20 to 100 epochs, patience 20, validation AUPR tolerance 0.005, validation direction balanced accuracy as the secondary checkpoint criterion, and the earliest epoch as the final tie-break. Seeds are 2024 through 2028.

The repository releases only the current SOURCE/NODE train-validation route. It includes direct positive splits and a CC0 upstream reconstruction path. Rights-restricted feature matrices, author-provided pH4 24 h values, full checkpoints, and manuscript-scale outputs remain outside this software release.

Release tag: v1.1.0. Software DOI: 10.5281/zenodo.22673944. Supporting data DOI: 10.5281/zenodo.22680146.
