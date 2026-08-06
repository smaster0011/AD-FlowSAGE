from adflowsage.inference import canonical_dryrun
def test_canonical_dryrun_executes(canonical_manifest,tmp_path):
    result=canonical_dryrun(canonical_manifest,tmp_path/"out",topk_per_source=1); assert result["summary"]["combined_loss_backward_pass"]
