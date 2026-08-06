# Reproduction workflow

## Tier 1: installation and architecture validation

Install the package and run `pytest`. The tests cover shared propagation, receiver normalization, antisymmetric direction scoring, logit-based losses, leakage guards, fixture checkpoint selection, CLI execution, and frozen-network validation.

## Tier 2: released-data validation

Run `adflowsage-validate-formal` against the companion data release, followed by the real-data fold dry-run and frozen-network validation described in the root README. These workflows open actual released inputs and verify the registered protocol without launching the full training grid.

## Tier 3: bounded executable workflows

The portable CLIs support small neural runs, Pearson and GENIE3 smoke runs, candidate-subset inference with a supplied checkpoint, consensus fixtures, and source-data summaries.

## Tier 4: complete historical experiment record

The complete manuscript experiment grid used multiple feature controls, depths, ablations, methods, grouped designs, folds, and seeds. Registered assets, frozen results, and byte-preserved author scripts are included, but a full rerun requires substantial compute and adaptation of the archived scripts. The release does not claim one-command reproduction of every historical training job.

The manuscript-supporting results should be verified primarily against the released splits, configurations, benchmark tables, predictions, source data, network exports, provenance records, and SHA256 manifests.
