# Graph Upgrade Scaffold

This package prepares the repository for migration from tabular AML modeling to graph-based detection.

## Included Components

- pattern_catalog.py
  - Canonical FATF pattern list (8 categories).
- graph_upgrade_config.py
  - Shared configuration contract for model, motifs, features, UI, and targets.
- motif_templates.py
  - Starter GraphFrames motif patterns for deterministic matching.
- structural_features.py
  - Structural feature scaffold: degree, centrality, and node embedding proxy.
- ui_contract.py
  - Pattern dropdown and confidence score schemas for dashboard integration.
- prepare_graph_upgrade.py
  - Exports graph upgrade config/catalog/template artifacts to data/.
- readiness_check.py
  - Validates dependency and artifact readiness and writes data/graph_upgrade_readiness.json.

## Quick Start

1. Export baseline upgrade artifacts:

python aml_dashboard/ml/graph_upgrade/prepare_graph_upgrade.py

2. Run readiness validation:

python aml_dashboard/ml/graph_upgrade/readiness_check.py

3. Inspect outputs in aml_dashboard/data/:
- graph_upgrade_config.json
- fatf_pattern_catalog.json
- motif_templates.json
- graph_upgrade_readiness.json
