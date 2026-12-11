import sys
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
from decision_tree import classify_point
from random_forest import RandomForest

NTREES = [1, 5, 10, 20, 30, 40, 50]
DEPTHS = [5, 15]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def predict_first(forest, X, n):
    answers = []
    for row in X:
        votes = []
        for tree in forest.trees[:n]:
            votes.append(classify_point(tree, row))
        answers.append(max(set(votes), key=votes.count))
    return np.array(answers)


def main(name):
    np.random.seed(0)
    X, y, is_numeric = data.load_for_trees(name)
    folds = data.stratified_folds(y, 10, 0)

    scores = {}
    for d in DEPTHS:
        settings = {"min_size_for_split": 5, "min_gain": 0.0, "max_depth": d}
        for n in NTREES:
            scores[(d, n)] = []
        for i in range(10):
            test = folds[i]
            others = []
            for j in range(10):
                if j != i:
                    others.append(folds[j])
            train = np.concatenate(others)

            # a forest with n trees is just the first n trees of the 50 tree forest
            forest = RandomForest(max(NTREES), is_numeric, settings)
            forest.train(X[train], y[train])
            for n in NTREES:
                pred = predict_first(forest, X[test], n)
                scores[(d, n)].append(data.acc_f1(y[test], pred))
            print(name, "depth", d, "fold", i + 1, "done", flush=True)

    table = []
    for d in DEPTHS:
        for n in NTREES:
            acc, f1 = np.mean(scores[(d, n)], axis=0)
            table.append({"max_depth": d, "ntree": n, "accuracy": acc, "f1": f1})
            print("depth", d, "ntree", n, "accuracy", round(acc, 4), "f1", round(f1, 4))

    best = table[0]
    for r in table:
        if r["f1"] > best["f1"] or (r["f1"] == best["f1"] and r["accuracy"] > best["accuracy"]):
            best = r
    print("Best:", best)
    f = open(os.path.join(OUT, "rf_" + name + ".json"), "w")
    json.dump({"table": table, "best": best}, f, indent=1, default=float)
    f.close()

    # plain black graph for the best max depth
    xs = []
    accs = []
    f1s = []
    for r in table:
        if r["max_depth"] == best["max_depth"]:
            xs.append(r["ntree"])
            accs.append(r["accuracy"])
            f1s.append(r["f1"])
    plt.figure()
    plt.plot(xs, accs, color="black", marker="o", label="Accuracy")
    plt.plot(xs, f1s, color="black", marker="x", linestyle="--", label="F1-score")
    plt.xlabel("ntree")
    plt.ylabel("Score")
    plt.title("Random Forest on " + name + " (max depth " + str(best["max_depth"]) + ")")
    plt.legend()
    plt.savefig(os.path.join(OUT, "rf_" + name + ".png"), dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
