from pathlib import Path

from adflowsage.formal_portable.render_source_data_summaries import main


def test_truthful_source_summary_names(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "table.csv").write_text("label,value\na,1\nb,2\n", encoding="utf-8")
    assert main(["--source-dir", str(source), "--output-root", str(tmp_path / "out")]) == 0
    outputs = list((tmp_path / "out").glob("*.png"))
    assert outputs and all(path.name.startswith("source_summary_") for path in outputs)
    assert not any(path.name.startswith("Figure") for path in outputs)


def test_frozen_manuscript_objects_present(release_root):
    figures = release_root / "frozen_manuscript_figures"
    assert len(list(figures.glob("Figure*.pdf"))) == 5
