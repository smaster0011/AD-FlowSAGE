"""CPU quickstart exercising the installed AD-FlowSAGE implementation."""
from __future__ import annotations
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np
import torch
from adflowsage.config import ADFlowSAGEV2TorchConfig
from adflowsage.leakage_guards import unordered_pair
from adflowsage.losses import combined_loss_components
from adflowsage.model import ADFlowSAGEV2Torch

def load_inputs(base):
    with (base/"data"/"node_features.csv").open(newline="",encoding="utf-8") as h: rows=list(csv.DictReader(h))
    names=[r["gene"] for r in rows]; features=[c for c in rows[0] if c!="gene"]
    x=torch.tensor([[float(r[c]) for c in features] for r in rows],dtype=torch.float32)
    with (base/"data"/"relations.csv").open(newline="",encoding="utf-8") as h: relations=list(csv.DictReader(h))
    return names,{n:i for i,n in enumerate(names)},x,relations

def tensors(rows,index):
    edges=torch.tensor([[index[r["source"]],index[r["target"]]] for r in rows],dtype=torch.long)
    labels=torch.tensor([float(r["label"]) for r in rows]); evaluable=labels.bool()
    return edges,labels,torch.ones_like(labels),evaluable,torch.zeros_like(evaluable)

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--config",required=True); args=p.parse_args(argv)
    settings=json.loads(Path(args.config).read_text(encoding="utf-8")); base=Path(__file__).resolve().parent
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    torch.manual_seed(settings["seed"]); np.random.seed(settings["seed"])
    names,index,x,relations=load_inputs(base)
    train_rows=[r for r in relations if r["partition"]=="train"]
    validation_rows=[r for r in relations if r["partition"]=="validation"]
    train=tensors(train_rows,index); validation=tensors(validation_rows,index)
    train_positive=train[0][train[1].bool()]
    protected_rows=[r for r in train_rows if r["label"]=="0"]+validation_rows
    protected={unordered_pair(index[r["source"]],index[r["target"]]) for r in protected_rows}
    for r in protected_rows:
        a,b=index[r["source"]],index[r["target"]]
        assert unordered_pair(a,b) in protected and unordered_pair(b,a) in protected
    positive_pairs={unordered_pair(*e) for e in train_positive.tolist()}
    augmentation=[(a,b) for a in range(len(names)) for b in range(len(names))
                  if a!=b and unordered_pair(a,b) not in protected and unordered_pair(a,b) not in positive_pairs]
    assert len(augmentation)==len(set(augmentation))
    assert all(a!=b and unordered_pair(a,b) not in protected for a,b in augmentation)
    augmentation=torch.tensor(augmentation,dtype=torch.long)
    cfg=ADFlowSAGEV2TorchConfig(input_dim=x.shape[1],hidden_dim=settings["hidden_dim"],
        topk_per_source=settings["top_k_per_source"],direction_loss_weight=0.5,
        refinement_count=1,attention_dropout=0.0)
    model=ADFlowSAGEV2Torch(cfg); optimizer=torch.optim.Adam(model.parameters(),lr=settings["learning_rate"])
    start=time.perf_counter(); epoch_losses=[]
    for _ in range(settings["epochs"]):
        model.train(); optimizer.zero_grad()
        out=model(x,train[0],train_positive,augmentation,protected,list(range(4)))
        loss=combined_loss_components(out["s1"],train[1],out["direction_logit"],train[2],train[3],train[4],out["p0"],out["p1"],direction_weight=cfg.direction_loss_weight)
        loss["total_loss"].backward(); optimizer.step(); epoch_losses.append(float(loss["total_loss"].detach()))
    model.eval()
    with torch.no_grad():
        valid=model(x,validation[0],train_positive,augmentation,protected,list(range(4)))
        valid_loss=combined_loss_components(valid["s1"],validation[1],valid["direction_logit"],validation[2],validation[3],validation[4],valid["p0"],valid["p1"],direction_weight=cfg.direction_loss_weight)
        graph_rows=[tuple(map(int,r)) for r in valid["persistent_graph_edges"].tolist()]
        assert len(graph_rows)==len(set(graph_rows)) and all(a!=b for a,b in graph_rows)
        violations=sum(unordered_pair(a,b) in protected for a,b in graph_rows); assert violations==0
        backbone=set(map(tuple,train_positive.tolist()))
        score_edges=torch.tensor([(a,b) for a in range(4) for b in range(4,len(names)) if unordered_pair(a,b) not in protected and (a,b) not in backbone],dtype=torch.long)
        scored=model(x,score_edges,train_positive,augmentation,protected,list(range(4)))
    rows=[]
    for e,p1,pdir,w in zip(score_edges.tolist(),scored["p1"].tolist(),scored["Pdir"].tolist(),scored["W"].tolist()):
        values=(float(p1),float(pdir),float(w)); assert all(math.isfinite(v) for v in values)
        rows.append((names[e[0]],names[e[1]],*values))
    output=base/"output"; output.mkdir(exist_ok=True); score_path=output/"directed_candidate_scores.csv"
    with score_path.open("w",newline="",encoding="utf-8") as h:
        w=csv.writer(h,lineterminator="\n"); w.writerow(["source","target","ordered_support_p1","Pdir","directed_confidence_W"]); w.writerows(rows)
    receipt={"status":"PASS","uses_public_adflowsage_package":True,"standalone_model_reimplementation":False,
        "seed":settings["seed"],"epochs":settings["epochs"],"direction_loss_weight":cfg.direction_loss_weight,
        "graph_edges":len(graph_rows),"protected_pair_violations":violations,
        "duplicate_graph_edges":len(graph_rows)-len(set(graph_rows)),"self_loops":sum(a==b for a,b in graph_rows),
        "validation_rows":len(validation_rows),"validation_total_loss":float(valid_loss["total_loss"]),
        "output_rows":len(rows),"flow_call_count":model.flow_call_count,
        "attention_call_count":model.attention_call_count,"refinement_call_count":model.refinement_call_count,
        "runtime_seconds":round(time.perf_counter()-start,3),"epoch_losses":epoch_losses}
    (output/"run_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt,sort_keys=True))
if __name__=="__main__": main()
