# Compute requirements

Fixture tests and real-data dry-runs run on CPU. The formal manuscript design spans multiple feature modes, depths, ablations, matched-input methods, five random seeds, five SOURCE folds, and five NODE folds.

A complete rerun is substantially more expensive than the validation workflows and was not launched while creating this release. Users planning full training or 418,488-candidate inference should provision appropriate CPU/GPU resources, storage, and runtime, and adapt the archived experiment scripts to their environment.
