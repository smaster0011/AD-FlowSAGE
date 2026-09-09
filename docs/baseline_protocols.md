# Comparator protocols

All matched-input methods use the same 2,633 by 293 expression matrix, labeled positive relations, seed-specific negative pools, and SOURCE/NODE train-validation partitions. Pearson produces the specified correlation score; GENIE3 produces regulator-target importance. Validation selects each method's F1 threshold.

GCLink-adapted follows Yu et al., *GCLink: a graph contrastive link prediction framework for gene regulatory network inference* (Bioinformatics, 2025), upstream https://github.com/Yoyiming/GCLink. The audited wrapper used the shared expression matrix and relation assets, both grouped designs, Adam with learning rate 0.003, exactly 30 epochs, the final checkpoint, validation only for F1 threshold selection, and the adapted GCLink/GENELink attention score. Frozen wrapper SHA-256: `95e3d9012b1950b65e285d0c2b1d5cedd66656845093c3e6fbaf4dfe7dcd0c93`.

GRANet-adapted follows Zhou et al., *GRANet: a graph residual attention network for gene regulatory network inference* (Briefings in Bioinformatics, 2025), upstream https://github.com/HaoWuLab-Bioinformatics/GRANet. The audited wrapper used the same matrix and relation assets, both grouped designs, Adam with learning rate 0.0004, exactly 30 epochs, the final checkpoint, validation only for F1 threshold selection, and the adapted residual-attention score. Frozen wrapper SHA-256: `4ce25257b07d56f10c8ebfaf5b6df415efcdfaf3eadfaba499d3912e33947aff`.

The third-party implementations are not redistributed. No unavailable optimizer, architecture width, or other setting is inferred.
