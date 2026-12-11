import math
import numpy as np


def read_dataset(file_path):
    lines = []
    with open(file_path) as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line.split(","))

    header = lines[0]
    rows = lines[1:]
    label_col = header.index("label")

    y = []
    for row in rows:
        y.append(int(float(row[label_col])))

    columns = []
    is_numeric = []
    for c in range(len(header)):
        if c == label_col:
            continue

        column = []
        if header[c].endswith("_num"):
            is_numeric.append(True)
            for row in rows:
                column.append(float(row[c]))
        else:
            is_numeric.append(False)
            codes = {}
            for row in rows:
                if row[c] not in codes:
                    codes[row[c]] = len(codes)
                column.append(codes[row[c]])
        columns.append(column)

    X = np.array(columns, dtype=float).T
    return X, np.array(y), is_numeric


def entropy(labels):
    if len(labels) == 0:
        return 0
    result = 0
    for count in np.bincount(labels):
        if count > 0:
            p = count / len(labels)
            result -= p * math.log2(p)
    return result


def information_gain(labels, groups):
    remaining = 0
    for group in groups:
        remaining += len(group) / len(labels) * entropy(group)
    return entropy(labels) - remaining


def majority_label(labels):
    return int(np.argmax(np.bincount(labels)))


def numeric_split(column, y):
    threshold = column.mean()
    left = y[column <= threshold]
    right = y[column > threshold]
    if len(left) == 0 or len(right) == 0:
        return -1, None
    return information_gain(y, [left, right]), threshold


def categorical_split(column, y):
    groups = []
    for value in np.unique(column):
        groups.append(y[column == value])
    if len(groups) < 2:
        return -1, None
    return information_gain(y, groups), None


def build_tree(X, y, is_numeric, available, m, settings, depth=0):
    majority = majority_label(y)

    if len(set(y)) == 1 or len(available) == 0:
        return {"leaf": True, "label": majority}
    if len(y) < settings["min_size_for_split"] or depth >= settings["max_depth"]:
        return {"leaf": True, "label": majority}

    if m < len(available):
        candidates = np.random.choice(available, m, replace=False)
    else:
        candidates = available

    best_gain = -1
    best_attr = None
    best_threshold = None
    for a in candidates:
        if is_numeric[a]:
            gain, threshold = numeric_split(X[:, a], y)
        else:
            gain, threshold = categorical_split(X[:, a], y)
        if gain > best_gain:
            best_gain = gain
            best_attr = a
            best_threshold = threshold

    if best_attr is None or best_gain <= settings["min_gain"]:
        return {"leaf": True, "label": majority}

    node = {"leaf": False, "attr": best_attr, "default_label": majority}
    column = X[:, best_attr]

    if is_numeric[best_attr]:
        left = column <= best_threshold
        node["threshold"] = best_threshold
        node["left"] = build_tree(X[left], y[left], is_numeric, available, m, settings, depth + 1)
        node["right"] = build_tree(X[~left], y[~left], is_numeric, available, m, settings, depth + 1)
    else:
        remaining = []
        for a in available:
            if a != best_attr:
                remaining.append(a)
        node["branches"] = {}
        for value in np.unique(column):
            rows = column == value
            node["branches"][value] = build_tree(X[rows], y[rows], is_numeric, remaining, m, settings, depth + 1)

    return node


def classify_point(tree, row):
    while not tree["leaf"]:
        value = row[tree["attr"]]
        if "threshold" in tree:
            if value <= tree["threshold"]:
                tree = tree["left"]
            else:
                tree = tree["right"]
        else:
            if value not in tree["branches"]:
                return tree["default_label"]
            tree = tree["branches"][value]
    return tree["label"]
