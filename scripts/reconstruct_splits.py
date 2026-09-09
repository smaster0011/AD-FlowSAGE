from pathlib import Path
import argparse, hashlib, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
EXPECTED_CANONICAL_SHA256="53914f12b99e7fc6aa99eaf32cb5ad0e6a2b1295f38cd449d125a6e9e0bf2348"
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def pid(a,b): return hashlib.sha256("|".join(sorted((str(a),str(b)))).encode()).hexdigest()
p=argparse.ArgumentParser(); p.add_argument("--canonical-reference",default=ROOT/"data_splits"/"canonical_reference_cc0.csv"); p.add_argument("--output",default="reconstructed_positive_splits"); a=p.parse_args()
canonical_path=Path(a.canonical_reference)
if canonical_path.resolve()==(ROOT/"data_splits"/"canonical_reference_cc0.csv").resolve() and digest(canonical_path)!=EXPECTED_CANONICAL_SHA256: raise SystemExit("Bundled canonical reference SHA-256 mismatch")
canonical=pd.read_csv(canonical_path,dtype=str)
if list(canonical.columns[:2]) != ["source","target"] or len(canonical)!=1104: raise SystemExit("Expected 1,104-row source,target canonical reference")
canonical["pair_id"]=[pid(s,t) for s,t in canonical[["source","target"]].itertuples(index=False,name=None)]
counts=canonical.groupby("pair_id").size(); model=canonical[~canonical.pair_id.isin(set(counts[counts>1].index))].copy()
if len(model)!=1098 or model.pair_id.nunique()!=1098: raise SystemExit("Canonical nonreciprocal modeling set mismatch")
lookup=model.set_index("pair_id"); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); checked=0; files=0
for membership in sorted((ROOT/"data_splits").glob("*/positive_membership/*.csv")):
    ids=pd.read_csv(membership,dtype=str)
    if ids.pair_id.duplicated().any() or not set(ids.pair_id).issubset(lookup.index): raise SystemExit(f"Invalid membership: {membership}")
    edge=lookup.loc[ids.pair_id,["source","target"]].reset_index()[["source","target","pair_id"]]
    direct=membership.parents[1]/"positive_edges"/(membership.stem.replace("_membership","")+"_edges.csv")
    if not edge.equals(pd.read_csv(direct,dtype=str)): raise SystemExit(f"Direct split mismatch: {direct}")
    design_out=out/membership.parents[1].name; design_out.mkdir(parents=True,exist_ok=True)
    edge.to_csv(design_out/direct.name,index=False,lineterminator="\n"); checked+=len(edge); files+=1
print(f"PASS files={files} recovered_positive_rows={checked} canonical_rows=1104 modeling_rows=1098 private_file_required=false")
