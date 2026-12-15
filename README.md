# Molecular Bioactivity Modelling with RDKit and XGBoost

## Research question

For a curated set of IC50 measurements against a single target, how well do molecular descriptors predict an activity threshold when evaluation uses chemical scaffolds held out from training?

## Current implementation

The prototype reads a local ChEMBL 35 SQLite database, computes six RDKit molecular descriptors, and trains an XGBoost classifier. Companion scripts contain earlier filtering and external ADMET experiments.

| File | Purpose |
| --- | --- |
| [`xgboost_dd_version_1`](xgboost_dd_version_1) | Data extraction, descriptor calculation, and prototype model training |
| [`ml_smilesfilter.py`](ml_smilesfilter.py), [`lipin2.py`](lipin2.py) | Earlier molecule-filtering experiments |
| [`admet_screen.py`](admet_screen.py) | Experimental external ADMET lookup that sends input SMILES to a third-party service |

## Data and evaluation limits

The current query filters for nanomolar measurements and assay confidence. It does not restrict records to a single target or to the IC50 measurement type. The script applies an IC50-to-pIC50 conversion across the returned records and labels values at pIC50 ≥ 6 as active. The resulting labels cannot support a target-specific IC50 benchmark. The prototype uses a random row split with seed 42, which can place repeated compounds or related scaffolds in both training and evaluation sets.

A receptor pocket and an independently embedded ligand have separate coordinate frames. The coordinate-distance heuristic in the legacy code provides no evidence of binding or pocket fit.

## Reproducibility status

An end-to-end run from a clean checkout has yet to be verified. The repository does not ship the ChEMBL database or model performance results.

## Next benchmark

1. Record the ChEMBL release, target identifier, assay filters, the IC50 measurement type, units, and relation filters.
2. Define how to handle replicate measurements and document the activity threshold.
3. Compare XGBoost with a simple baseline on identical scaffold-held-out splits. Report dataset size, class balance, ROC-AUC and PR-AUC.
4. Publish an evaluation figure from the verified run, along with the split manifest and configuration.

## License

[Apache License 2.0](LICENSE)
