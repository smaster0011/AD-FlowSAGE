from adflowsage.propagation import SharedReceiverCenteredPropagation
def test_one_shared_compatibility_and_message_projection():
    module=SharedReceiverCenteredPropagation(8); names=dict(module.named_modules())
    assert "compatibility" in names and "message_projection" in names
    assert not any(x in names for x in ("compat_out","compat_in","W_out","W_in","fusion_gate"))
