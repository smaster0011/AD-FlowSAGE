import tomllib
def test_required_dependencies(release_root):
    data=tomllib.loads((release_root/"pyproject.toml").read_text()); deps=" ".join(data["project"]["dependencies"]).lower()
    for name in ("torch","numpy","pandas","pyyaml","scikit-learn","networkx","openpyxl","matplotlib"): assert name in deps
