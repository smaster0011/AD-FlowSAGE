"""Rebuild the released canonical subset from the official CoryneRegNet 7 CC0 archive."""
from __future__ import annotations
import argparse, csv, hashlib, io, urllib.request, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URL="https://ndownloader.figshare.com/files/18517100"; ARCHIVE_MD5="2a5a2778411dc85cd897f8515ea527ff"
OUTPUT_SHA256="53914f12b99e7fc6aa99eaf32cb5ad0e6a2b1295f38cd449d125a6e9e0bf2348"; MEMBER="C_g_DSM_20300_=_ATCC_13032_regulations.csv"
def pair_id(a,b): return hashlib.sha256("|".join(sorted((a,b))).encode()).hexdigest()
def ordered_id(a,b): return hashlib.sha256(f"{a}|{b}".encode()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--archive"); p.add_argument("--output",default="canonical_reference_cc0.csv"); a=p.parse_args()
    raw=Path(a.archive).read_bytes() if a.archive else urllib.request.urlopen(URL).read()
    if hashlib.md5(raw).hexdigest()!=ARCHIVE_MD5: raise SystemExit("Official Figshare archive MD5 mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z: upstream=list(csv.DictReader(io.TextIOWrapper(z.open(MEMBER),encoding="utf-8")))
    identifiers=list(csv.DictReader((ROOT/"data_splits"/"canonical_upstream_record_ids.csv").open(encoding="utf-8"))); output=[]
    for item in identifiers:
        row=upstream[int(item["upstream_csv_line"])-2]; source=row["TF_locusTag"]; target=row["TG_locusTag"]
        if ordered_id(source,target)!=item["ordered_record_sha256"]: raise SystemExit("Upstream record identifier mismatch")
        output.append({"source":source,"target":target,"pair_id":pair_id(source,target),"upstream_csv_line":item["upstream_csv_line"]})
    path=Path(a.output)
    with path.open("w",newline="",encoding="utf-8") as h: w=csv.DictWriter(h,fieldnames=list(output[0]),lineterminator="\n"); w.writeheader(); w.writerows(output)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=OUTPUT_SHA256: raise SystemExit("Canonical reference SHA-256 mismatch")
    print(f"PASS rows={len(output)} sha256={OUTPUT_SHA256} source=Figshare:10255619/file:18517100 license=CC0")
if __name__=="__main__": main()
