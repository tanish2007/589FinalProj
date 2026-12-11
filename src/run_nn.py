import sys
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
import nn

ALPHA = 0.5
ITERATIONS = 50
BATCH_SIZE = 32
ARCHITECTURES = [[4], [16], [8, 8], [16, 8]]
LAMBDAS = [0.0, 0.1]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def cross_validate(X, y, hidden, lam, k=10):
    layers = [X.shape[1]] + list(hidden) + [1]
    folds = data.stratified_folds(y, k, 0)
    scores = []
    for i in range(k):
        test = folds[i]
        others = []
        for j in range(k):
            if j != i:
                others.append(folds[j])
        train = np.concatenate(others)

        X_train, X_test = data.normalize(X[train], X[test])
        thetas = nn.train(layers, X_train, y[train], lam, ALPHA, ITERATIONS, BATCH_SIZE, 0)
        pred = (nn.predict(thetas, X_test) >= 0.5).astype(int)
        scores.append(data.acc_f1(y[test], pred))
    return np.mean(scores, axis=0)


def learning_curve(name, X, y, hidden, lam):
    folds = data.stratified_folds(y, 10, 0)
    test = folds[0]
    train = np.concatenate(folds[1:])
    X_train, X_test = data.normalize(X[train], X[test])
    layers = [X.shape[1]] + list(hidden) + [1]

    sizes = []
    for s in [5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560]:
        if s < len(train):
            sizes.append(s)
    sizes.append(len(train))

    rng = np.random.default_rng(1)
    points = []
    for s in sizes:
        total = 0.0
        for r in range(5):
            pick = rng.choice(len(train), s, replace=False)
            thetas = nn.train(layers, X_train[pick], y[train][pick], lam, ALPHA, ITERATIONS, BATCH_SIZE, r)
            total = total + nn.cost(thetas, X_test, y[test], 0.0)
        points.append((s, total / 5))
        print("training instances", s, "J", round(total / 5, 4), flush=True)

    xs = []
    js = []
    for p in points:
        xs.append(p[0])
        js.append(p[1])
    plt.figure()
    plt.plot(xs, js, marker="o")
    plt.xscale("log")
    plt.xlabel("number of training instances")
    plt.ylabel("J on the test fold")
    plt.title("Neural network on " + name + ", hidden layers " + str(hidden) + ", lambda " + str(lam))
    plt.grid(True)
    plt.savefig(os.path.join(OUT, "nn_" + name + ".png"), dpi=150)
    return points


def main(name):
    X, y = data.load_for_nn(name)
    print(name, X.shape, flush=True)

    table = []
    for hidden in ARCHITECTURES:
        for lam in LAMBDAS:
            acc, f1 = cross_validate(X, y, hidden, lam)
            table.append({"hidden": hidden, "lambda": lam, "accuracy": acc, "f1": f1})
            print("hidden layers", hidden, "lambda", lam, "accuracy", round(acc, 4), "f1", round(f1, 4), flush=True)

    best = table[0]
    for r in table:
        if r["f1"] > best["f1"] or (r["f1"] == best["f1"] and r["accuracy"] > best["accuracy"]):
            best = r
    print("Best:", best, flush=True)

    points = learning_curve(name, X, y, best["hidden"], best["lambda"])
    f = open(os.path.join(OUT, "nn_" + name + ".json"), "w")
    json.dump({"table": table, "best": best, "learning_curve": points}, f, indent=1, default=float)
    f.close()


if __name__ == "__main__":
    main(sys.argv[1])
