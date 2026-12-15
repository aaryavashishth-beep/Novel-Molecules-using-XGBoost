# Molecular Bioactivity Modelling with RDKit and XGBoost

An exploratory cheminformatics project using ChEMBL bioactivity records, RDKit molecular features, and XGBoost classification.

## Repository contents

| File | Purpose |
| --- | --- |
| [`xgboost_dd_version_1`](xgboost_dd_version_1) | Modelling prototype that queries a local ChEMBL 35 SQLite database and contains code for feature generation and classifier evaluation. |
| [`ml_smilesfilter.py`](ml_smilesfilter.py) and [`lipin2.py`](lipin2.py) | Earlier molecule-screening experiments. |
| [`admet_screen.py`](admet_screen.py) | Experimental ADMET filtering script that submits SMILES to an external service. |

## Inputs and limitations

The modelling prototype expects a local ChEMBL 35 SQLite database. The scripts are development snapshots. A clean-install end-to-end run has yet to be verified. Assay selection and activity labels need an audit before the model can support a target-specific claim. Screening predictions are computational hypotheses.

The older screening code includes a coordinate-distance heuristic. An isolated ligand conformer and a receptor pocket occupy independent coordinate frames until a pose is placed in the receptor frame. The resulting distance has no interpretation as a measure of binding or pocket fit.

## Reproducibility milestone

Document the dataset query and activity labels, add a pinned environment and a small input fixture, and report performance on a held-out scaffold split against a simple baseline.

## License

See [LICENSE](LICENSE).
