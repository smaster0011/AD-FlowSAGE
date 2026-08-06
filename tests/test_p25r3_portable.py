from argparse import Namespace

import pandas as pd
import pytest

from adflowsage.formal_portable import ThirdPartyDependencyUnavailable
from adflowsage.formal_portable.common import candidate_universe
from adflowsage.formal_portable.run_baselines import main as baseline_main
from adflowsage.formal_portable.run_neural import build_formal_command, parser


def _args(**updates):
    values = dict(data_root="data", output_root="out", design="SOURCE", fold=0, seed=2024, method="ADFlowSAGE", feature_mode="Full435", depth=1, ablation="FULL")
    values.update(updates)
    return Namespace(**values)


def test_fold_zero_is_preserved_and_nonexistent_fold_fails():
    parsed = parser().parse_args(["--data-root", "d", "--output-root", "o", "--design", "SOURCE", "--fold", "0", "--seed", "2024", "--method", "ADFlowSAGE", "--feature-mode", "Full435", "--depth", "1", "--ablation", "FULL", "--dry-run"])
    assert parsed.fold == 0
    with pytest.raises(SystemExit):
        parser().parse_args(["--data-root", "d", "--output-root", "o", "--design", "SOURCE", "--fold", "5", "--seed", "2024", "--dry-run"])


def test_formal_command_requires_both_explicit_flags():
    command = build_formal_command(_args())
    assert "--execute-formal" in command
    assert "--acknowledge-compute-cost" in command


def test_targeted_third_party_failure_does_not_import_dependency(tmp_path):
    with pytest.raises(ThirdPartyDependencyUnavailable, match="not redistributed"):
        baseline_main(["--data-root", str(tmp_path), "--output-root", str(tmp_path), "--design", "SOURCE", "--fold", "0", "--seed", "2024", "--method", "GCLinkAdapted", "--dry-run"])


def test_candidate_universe_count(tmp_path):
    model_inputs = tmp_path / "01_model_inputs"
    gold = tmp_path / "03_gold_and_splits"
    model_inputs.mkdir(parents=True)
    gold.mkdir(parents=True)
    genes = [f"g{i:04d}" for i in range(2633)]
    pd.DataFrame({"gene_id": genes, "x": range(2633)}).to_csv(model_inputs / "Full435_2633_genes.csv", index=False)
    pd.DataFrame({"project_node_id": genes[:159]}).to_csv(gold / "regulator_annotation_159.csv", index=False)
    loaded, pairs = candidate_universe(tmp_path)
    assert loaded == genes
    assert len(pairs) == 418_488
    assert all(source != target for source, target in pairs)
