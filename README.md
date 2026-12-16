# CS 589 Final Project (Fall 2026)

Compare ML algorithms (our own implementations, no ML libraries) on four datasets:
Digits (loaded from scikit-learn, data loading only), Parkinson's, Rice, Credit Approval.

## Layout
- `data/` - CSV datasets (Digits is loaded via `sklearn.datasets.load_digits`)
- `src/` - algorithm implementations, cross-validation, experiment scripts
- `figures/` - learning curves / graphs
- `report/` - `table_results.tgn` (Tables Generator template); the report itself is on Overleaf

## Rules
- No ML libraries (numpy / matplotlib only). Always state whose implementation is used per dataset.
- Stratified 10-fold CV; report accuracy and F1.

## How to run
Python 3.13 with numpy, matplotlib, scikit-learn (Digits loading only), from the repo root:
```
python src/run_experiments.py digits       # prints the results, saves figures/digits_*.png
python src/run_experiments.py parkinsons   # prints the results, saves figures/parkinsons_*.png
```
Rice and Credit (teammate), `<dataset>` is the dataset name:
```
python src/run_rf.py <dataset>
python src/run_nn.py <dataset>
```

## Whose implementation
- Digits, Parkinson's: Shyam's k-NN (HW1) and neural network (HW4) - `src/ml.py`, `src/run_experiments.py`
- Rice, Credit: teammate's random forest and neural network - `src/random_forest.py`, `src/decision_tree.py`, `src/nn.py`, `src/data.py`, `src/run_rf.py`, `src/run_nn.py`

## Workflow
Work on a branch (`git checkout -b <name>/<task>`), open a pull request, merge to `main`.
