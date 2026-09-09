# Third-party notices

## Data sources

The canonical reference is a 1,104-row subset of the official CoryneRegNet 7 dataset. Figshare article 10255619, file 18517100, DOI 10.6084/m9.figshare.10255619.v1 identifies the dataset license as CC0. The source article also states that generated CSV data are supplied free of charge. The release includes exact upstream row identifiers, archive and output checksums, attribution, and a rebuild script.

STRING download data are CC BY 4.0. The study used STRING v12 data for taxon 196627, filtered at combined score 700. No STRING-derived values are included here. NCBI places no restriction on GEO distribution while noting possible submitter intellectual-property claims; no GSE171302-derived expression matrix is included here. KEGG-derived indicators and author-provided pH4 24 h values are omitted because their redistribution was not cleared.

## Comparator software

No GCLink- or GRANet-derived implementation is redistributed because no explicit repository license was identified. Upstream sources are https://github.com/Yoyiming/GCLink and https://github.com/HaoWuLab-Bioinformatics/GRANet. See `docs/baseline_protocols.md` for papers, inputs, partitions, schedules, validation use, output scores, adaptations, and authenticated wrapper hashes.

## Runtime dependencies

PyTorch, NumPy, pandas, PyYAML, scikit-learn, NetworkX, openpyxl, Matplotlib, PyArrow, setuptools, and pytest remain under their own licenses.
