"""Digits and Parkinson's experiments (k-NN and neural network).

Run:  python src/run_experiments.py digits
      python src/run_experiments.py parkinsons

The structure follows HW4 experiments.py (grid -> best setting -> learning curve)
and the k-NN graph follows HW1 knn.py (accuracy vs k with std error bars).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ml

K_FOLDS = 10
ALPHA = 0.5
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31]

# (hidden layers, lambda, alpha, epochs, batch size)
NN_SETTINGS = {
    "digits": [
        ([16], 0.0, 0.5, 100, 32),
        ([32], 0.0, 0.5, 100, 32),
        ([64], 0.0, 0.5, 100, 32),
        ([32], 0.01, 0.5, 100, 32),
        ([32], 0.1, 0.5, 100, 32),
        ([32, 16], 0.0, 0.5, 100, 32),
        ([64, 32], 0.01, 0.5, 100, 32),
        ([32], 0.0, 0.1, 100, 32),
    ],
    "parkinsons": [
        ([4], 0.0, 0.5, 300, 16),
        ([8], 0.0, 0.5, 300, 16),
        ([16], 0.0, 0.5, 300, 16),
        ([8], 0.1, 0.5, 300, 16),
        ([8], 1.0, 0.5, 300, 16),
        ([16], 0.1, 0.5, 300, 16),
        ([8, 4], 0.1, 0.5, 300, 16),
        ([8], 0.1, 0.1, 300, 16),
    ],
}

# sizes of the training sets used for the learning curve
CURVE_SIZES = {
    "digits": [20, 50, 100, 200, 400, 800, 1200],
    "parkinsons": [5, 10, 20, 40, 80, 120, 160],
}

DATASETS = {"digits": "Digits", "parkinsons": "Parkinson's"}
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG_DIR = os.path.join(ROOT, "figures")


def load_dataset(key):
    if key == "digits":
        from sklearn import datasets  # only used to load the data
        X, y = datasets.load_digits(return_X_y=True)
        return X.astype(float), y.astype(int)

    data = np.genfromtxt(os.path.join(ROOT, "data", "parkinsons.csv"), delimiter=",", skip_header=1)
    return data[:, :-1], data[:, -1].astype(int)


def split(folds, i):
    test_idx = folds[i]
    train_idx = [j for f in range(len(folds)) if f != i for j in folds[f]]
    return np.array(train_idx), np.array(test_idx)


def metrics(y_true, y_pred, classes):
    if len(classes) == 2:
        return ml.compute_metrics(y_true, y_pred)
    return ml.compute_metrics_multiclass(y_true, y_pred, classes)


def targets(y, classes):
    """Network targets: one column for 2 classes (as in HW4), one-hot otherwise."""
    if len(classes) == 2:
        return y.reshape(-1, 1)
    return np.eye(len(classes))[y]


def knn_predict(X_train, y_train, X_test, k):
    return np.array([ml.classify_point(X_train, y_train, p, k) for p in X_test])


def run_knn(X, y, folds, classes):
    accs = {k: [] for k in K_VALUES}
    f1s = {k: [] for k in K_VALUES}

    for i in range(K_FOLDS):
        train_idx, test_idx = split(folds, i)
        X_train, X_test = ml.normalize(X[train_idx], X[test_idx])

        for k in K_VALUES:
            pred = knn_predict(X_train, y[train_idx], X_test, k)
            acc, f1 = metrics(y[test_idx], pred, classes)
            accs[k].append(acc)
            f1s[k].append(f1)
        print(f"  k-NN fold {i + 1}/{K_FOLDS} done", flush=True)

    return {k: {"acc": np.mean(accs[k]), "acc_std": np.std(accs[k]),
                "f1": np.mean(f1s[k]), "f1_std": np.std(f1s[k])} for k in K_VALUES}


def cross_validate_nn(X, y, folds, classes, hidden, lam, alpha, epochs, batch_size):
    n_out = 1 if len(classes) == 2 else len(classes)
    layers = [X.shape[1]] + list(hidden) + [n_out]

    accs, f1s = [], []
    for i in range(K_FOLDS):
        train_idx, test_idx = split(folds, i)
        X_train, X_test = ml.normalize(X[train_idx], X[test_idx])

        thetas = ml.train(layers, X_train, targets(y[train_idx], classes), lam, alpha, epochs, batch_size)

        acc, f1 = metrics(y[test_idx], ml.predict(thetas, X_test), classes)
        accs.append(acc)
        f1s.append(f1)

    return {"acc": np.mean(accs), "acc_std": np.std(accs), "f1": np.mean(f1s), "f1_std": np.std(f1s)}


def setting_name(s):
    hidden, lam, alpha, epochs, batch_size = s
    return f"hidden={hidden}, lambda={lam}, alpha={alpha}, epochs={epochs}, batch={batch_size}"


def learning_curve(X, y, folds, classes, setting, key, repeats=3):
    """Test-set J after training on n random training instances (HW4).
    Uses fold 0 as the test set and averages over a few random subsets."""
    hidden, lam, alpha, epochs, batch_size = setting
    train_idx, test_idx = split(folds, 0)

    X_train, X_test = ml.normalize(X[train_idx], X[test_idx])
    Y_train, Y_test = targets(y[train_idx], classes), targets(y[test_idx], classes)
    n_out = 1 if len(classes) == 2 else len(classes)
    layers = [X.shape[1]] + list(hidden) + [n_out]

    sizes = CURVE_SIZES[key] + [len(train_idx)]
    costs = []
    for n in sizes:
        total = 0
        for _ in range(repeats):
            pick = np.random.choice(len(train_idx), n, replace=False)
            thetas = ml.train(layers, X_train[pick], Y_train[pick], lam, alpha, epochs, batch_size)
            total += ml.cost(thetas, X_test, Y_test, 0.0)
        costs.append(total / repeats)
        print(f"  n_train={n:4d}  test J={costs[-1]:.4f}", flush=True)
    return sizes, costs


def plot_knn(knn, key, metric, label):
    plt.figure(figsize=(8, 5))
    plt.errorbar(K_VALUES, [knn[k][metric] for k in K_VALUES],
                 yerr=[knn[k][metric + "_std"] for k in K_VALUES], fmt="-o", capsize=3)
    plt.xlabel("k")
    plt.ylabel(label)
    plt.title(f"k-NN {label.lower()} on {DATASETS[key]} (10-fold cross-validation)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    suffix = "" if metric == "acc" else "_f1"
    plt.savefig(os.path.join(FIG_DIR, f"{key}_knn{suffix}.png"))
    plt.close()


def plot_curve(sizes, costs, key, hidden, lam, alpha):
    plt.figure(figsize=(6, 4))
    plt.plot(sizes, costs, marker="o")
    plt.xlabel("Number of training instances")
    plt.ylabel("Cost J on the test set")
    plt.title(f"{DATASETS[key]} {hidden}  $\\lambda$={lam}  $\\alpha$={alpha}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{key}_nn.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    np.random.seed(0)
    os.makedirs(FIG_DIR, exist_ok=True)

    key = sys.argv[1]
    X, y = load_dataset(key)
    classes = np.unique(y)
    print(f"dataset: {DATASETS[key]} ({len(y)} instances, {X.shape[1]} attributes)")

    # the same folds are used for every algorithm and setting
    folds = ml.stratified_folds(y, K_FOLDS)

    print("k-NN:")
    knn = run_knn(X, y, folds, classes)
    best_k = max(K_VALUES, key=lambda k: knn[k]["acc"] + knn[k]["f1"])
    print(f"best k = {best_k}: {knn[best_k]}")
    plot_knn(knn, key, "acc", "Accuracy")

    print("neural network:")
    nn_results = {}
    for s in NN_SETTINGS[key]:
        nn_results[setting_name(s)] = cross_validate_nn(X, y, folds, classes, s[0], s[1], s[2], s[3], s[4])
        r = nn_results[setting_name(s)]
        print(f"  {setting_name(s)}  accuracy={r['acc']:.4f}  f1={r['f1']:.4f}", flush=True)

    best = max(NN_SETTINGS[key], key=lambda s: nn_results[setting_name(s)]["acc"] + nn_results[setting_name(s)]["f1"])
    print(f"best configuration: {setting_name(best)}")

    print("learning curve:")
    sizes, costs = learning_curve(X, y, folds, classes, best, key)
    plot_curve(sizes, costs, key, best[0], best[1], best[2])
