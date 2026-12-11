import csv
import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
FILES = {"rice": "rice.csv", "credit": "credit_approval.csv"}


def read_file(name):
    f = open(os.path.join(DATA_DIR, FILES[name]))
    rows = list(csv.reader(f))
    f.close()
    header = rows[0]
    rows = rows[1:]
    label_col = header.index("label")

    # turn the label text into 0 and 1
    names = []
    for r in rows:
        if r[label_col] not in names:
            names.append(r[label_col])
    names.sort()
    y = []
    for r in rows:
        y.append(names.index(r[label_col]))
    y = np.array(y)

    columns = []
    for c in range(len(header)):
        if c != label_col:
            columns.append(c)
    return rows, header, columns, y


def load_for_trees(name):
    rows, header, columns, y = read_file(name)
    X = []
    is_numeric = []
    for c in columns:
        if header[c].endswith("_num"):
            col = []
            for r in rows:
                col.append(float(r[c]))
            X.append(col)
            is_numeric.append(True)
        else:
            codes = {}
            col = []
            for r in rows:
                if r[c] not in codes:
                    codes[r[c]] = len(codes)
                col.append(codes[r[c]])
            X.append(col)
            is_numeric.append(False)
    return np.array(X, dtype=float).T, y, is_numeric


def load_for_nn(name):
    rows, header, columns, y = read_file(name)
    X = []
    for c in columns:
        if header[c].endswith("_num"):
            col = []
            for r in rows:
                col.append(float(r[c]))
            X.append(col)
        else:
            # one-hot encoding: one new column for each value
            values = []
            for r in rows:
                if r[c] not in values:
                    values.append(r[c])
            values.sort()
            for v in values:
                col = []
                for r in rows:
                    if r[c] == v:
                        col.append(1.0)
                    else:
                        col.append(0.0)
                X.append(col)
    return np.array(X, dtype=float).T, y.reshape(-1, 1).astype(float)


def stratified_folds(y, k, seed=0):
    rng = np.random.default_rng(seed)
    folds = []
    for i in range(k):
        folds.append([])
    labels = np.asarray(y).ravel()
    for c in np.unique(labels):
        rows = np.where(labels == c)[0]
        rng.shuffle(rows)
        for j in range(len(rows)):
            folds[j % k].append(rows[j])
    result = []
    for f in folds:
        result.append(np.array(f))
    return result


def normalize(X_train, X_test):
    low = X_train.min(axis=0)
    high = X_train.max(axis=0)
    span = high - low
    span[span == 0] = 1
    return (X_train - low) / span, (X_test - low) / span


def acc_f1(true, pred):
    true = np.asarray(true).ravel().astype(int)
    pred = np.asarray(pred).ravel().astype(int)
    tp = np.sum((pred == 1) & (true == 1))
    fp = np.sum((pred == 1) & (true == 0))
    fn = np.sum((pred == 0) & (true == 1))
    acc = np.mean(pred == true)
    if tp == 0:
        return acc, 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return acc, 2 * precision * recall / (precision + recall)
