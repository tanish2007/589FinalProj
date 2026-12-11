# CS 589 Final Project (Fall 2026)

Compare ML algorithms (our own implementations, no ML libraries) on four datasets:
Digits (loaded from scikit-learn, data loading only), Parkinson's, Rice, Credit Approval.

## Layout
- `data/` - CSV datasets (Digits is loaded via `sklearn.datasets.load_digits`)
- `src/` - algorithm implementations, cross-validation, experiment scripts
- `figures/` - learning curves / graphs
- `report/` - LaTeX report and `table_results.tgn` (Tables Generator template)

## Rules
- No ML libraries (numpy / matplotlib only). Always state whose implementation is used per dataset.
- Stratified 10-fold CV; report accuracy and F1.

## How to run
TODO: fill in once code is added (required for Gradescope).

## Workflow
Work on a branch (`git checkout -b <name>/<task>`), open a pull request, merge to `main`.
