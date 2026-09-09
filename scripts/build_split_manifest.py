from pathlib import Path
import csv, hashlib, re
ROOT=Path(__file__).resolve().parents[1]; data=ROOT/"data_splits"; rows=[]
for path in sorted(data.rglob("*.csv")):
    if path.name=="split_manifest.csv": continue
    rel=path.relative_to(ROOT).as_posix(); parts=path.relative_to(data).parts
    design=parts[0] if parts[0] in {"SOURCE","NODE"} else "canonical"
    fold_match=re.search(r"fold(\d+)",path.name); seed_match=re.search(r"seed(\d+)",path.name)
    partition="train" if "_train_" in path.name else "validation" if "_validation_" in path.name else "not_applicable"
    with path.open(encoding="utf-8",newline="") as h: reader=csv.reader(h); header=next(reader); count=sum(1 for _ in reader)
    content=("canonical_reference" if path.name=="canonical_reference_cc0.csv" else "canonical_upstream_ids" if path.name=="canonical_upstream_record_ids.csv" else parts[1] if len(parts)>2 else "split_asset")
    rows.append([rel,design,fold_match.group(1) if fold_match else "not_applicable",seed_match.group(1) if seed_match else "fixed",partition,content,count,",".join(header),hashlib.sha256(path.read_bytes()).hexdigest()])
with (data/"split_manifest.csv").open("w",newline="",encoding="utf-8") as h:
    w=csv.writer(h,lineterminator="\n"); w.writerow(["path","design","fold","seed","partition","content","row_count","schema","sha256"]); w.writerows(rows)
print(f"split_manifest=PASS files={len(rows)}")
