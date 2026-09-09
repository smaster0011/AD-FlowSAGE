from __future__ import annotations
import csv,hashlib
from pathlib import Path

root=Path(__file__).resolve().parents[1]
excluded={".venv",".quick","__pycache__",".pytest_cache","adflowsage.egg-info"}
files=[]
for path in root.rglob("*"):
    relative=path.relative_to(root)
    if not path.is_file() or any(part in excluded for part in relative.parts) or relative.as_posix() in {"release_manifest.csv","SHA256SUMS"} or relative.as_posix().startswith("examples/quickstart_adflowsage/output/"): continue
    files.append((relative.as_posix(),path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest()))
with (root/"release_manifest.csv").open("w",encoding="utf-8",newline="") as handle:
    writer=csv.writer(handle); writer.writerow(["path","bytes","sha256"]); writer.writerows(sorted(files))
with (root/"SHA256SUMS").open("w",encoding="utf-8",newline="\n") as handle:
    for relative,_,digest in sorted(files): handle.write(f"{digest}  {relative}\n")
