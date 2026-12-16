# CS 589 Final Project (Fall 2026)


## Layout
- `data/` - CSV datasets (Digits is loaded via `sklearn.datasets.load_digits`)
- `src/` - algorithm implementations, cross-validation, experiment scripts
- `figures/` - learning curves / graphs
- `report/` - `table_results.tgn` (Tables Generator template)already given to us

## How to run
Python 3.13 with numpy, matplotlib, scikit-learn (Digits loading only), from the repo root:
Digits and Parkinson's, `<dataset>` is the dataset name (`digits` or `parkinsons`):
```
python src/run_experiments.py <dataset>
```
Rice and Credit, `<dataset>` is the dataset name:
```
python src/run_rf.py <dataset>
python src/run_nn.py <dataset>
```

## Whose implementation
- Digits, Parkinson's: Shyam's k-NN  and neural network  - `src/ml.py`, `src/run_experiments.py`
- Rice, Credit: Tanish's random forest and neural network - `src/random_forest.py`, `src/decision_tree.py`, `src/nn.py`, `src/data.py`, `src/run_rf.py`, `src/run_nn.py`

