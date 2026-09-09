from pathlib import Path

def test_no_obsolete_route_assets(release_root):
    names=[p.as_posix().lower() for p in release_root.rglob("*")]
    obsolete="_".join(("test","blind"))
    assert not any(obsolete in name for name in names)
    assert not any("protocol_assets" in name for name in names)

def test_true_quickstart_uses_package(release_root):
    text=(release_root/"examples/quickstart_adflowsage/run_example.py").read_text(encoding="utf-8")
    assert "from adflowsage.model import ADFlowSAGEV2Torch" in text
    assert "from adflowsage.config import ADFlowSAGEV2TorchConfig" in text
    assert "from adflowsage.losses import combined_loss_components" in text
    assert "class ADFlowSAGE" not in text
    assert "direction_loss_weight=0.5" in text
