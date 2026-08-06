import csv,hashlib
def test_manifest_hashes(release_root):
    rows=list(csv.DictReader((release_root/"release_manifest.csv").open(encoding="utf-8"))); assert rows
    for row in rows:
        path=release_root/row["path"]; assert path.is_file(); assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
