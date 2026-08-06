import adflowsage.inference as module
def test_dryrun_passes_logits(monkeypatch,canonical_manifest,tmp_path):
    original=module.combined_loss_components; seen={}
    def capture(edge_logit,*args,**kwargs): seen["edge"]=edge_logit; seen["direction"]=args[1]; return original(edge_logit,*args,**kwargs)
    monkeypatch.setattr(module,"combined_loss_components",capture); result=module.canonical_dryrun(canonical_manifest,tmp_path/"out",topk_per_source=1)
    assert seen["edge"] is result["outputs"]["s1"] and seen["direction"] is result["outputs"]["direction_logit"]
