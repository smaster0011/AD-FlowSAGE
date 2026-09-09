# Third-party notices

## Not redistributed

This repository does not redistribute source implementations of **GCLink-adapted** or **GRANet-adapted**. Their names are retained to document the comparison protocol. Users who wish to run those methods must obtain the corresponding upstream software and satisfy its license and dependency requirements. The public package implements AD-FlowSAGE and the directly supported utilities described in the README.

The repository also does not redistribute raw STRING, KEGG, GEO, NCBI, or author-provided low-pH source files. The companion data release contains only the project-derived objects described in its provenance and licensing records.

## Runtime dependencies

PyTorch, NumPy, pandas, PyYAML, scikit-learn, NetworkX, openpyxl, Matplotlib, PyArrow, setuptools, and pytest are third-party projects distributed under their own licenses. They are installed from their normal package channels and are not relicensed by the AD-FlowSAGE authors.

## Attribution and reproducibility

Pearson scoring is implemented directly. The GENIE3-style smoke workflow uses scikit-learn tree ensembles and is not represented as a redistribution of third-party GENIE3 source code. Comparison results and source tables are supplied in the companion data release.
