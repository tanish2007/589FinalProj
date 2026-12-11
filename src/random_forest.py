import math
import numpy as np
from decision_tree import build_tree, classify_point


def training_set(features, labels):
    total_rows = len(labels)
    picked_rows = np.random.randint(0, total_rows, size=total_rows)
    return features[picked_rows], labels[picked_rows]


class RandomForest:
    def __init__(self, num_trees, is_numeric, settings):
        self.num_trees = num_trees
        self.is_numeric = is_numeric
        self.settings = settings
        self.trees = []

    def train(self, features, labels):
        num_columns = features.shape[1]
        columns_to_check = max(1, round(math.sqrt(num_columns)))
        all_columns = list(range(num_columns))

        self.trees = []
        for i in range(self.num_trees):
            tree_features, tree_labels = training_set(features, labels)
            tree = build_tree(tree_features, tree_labels, self.is_numeric,
                              all_columns, columns_to_check, self.settings)
            self.trees.append(tree)

    def predict(self, features):
        answers = []
        for row in features:
            votes = []
            for tree in self.trees:
                votes.append(classify_point(tree, row))
            answers.append(max(set(votes), key=votes.count))
        return np.array(answers)


def make_folds(labels, num_folds):
    folds = []
    for i in range(num_folds):
        folds.append([])

    for label in np.unique(labels):
        rows_of_label = np.where(labels == label)[0]
        np.random.shuffle(rows_of_label)
        pieces = np.array_split(rows_of_label, num_folds)
        for i in range(num_folds):
            folds[i].extend(pieces[i].tolist())

    for i in range(num_folds):
        folds[i] = np.array(folds[i])
    return folds


def get_scores(real, predicted):
    true_pos = np.sum((predicted == 1) & (real == 1))
    false_pos = np.sum((predicted == 1) & (real == 0))
    false_neg = np.sum((predicted == 0) & (real == 1))

    accuracy = np.mean(real == predicted)

    precision = 0
    if true_pos + false_pos > 0:
        precision = true_pos / (true_pos + false_pos)

    recall = 0
    if true_pos + false_neg > 0:
        recall = true_pos / (true_pos + false_neg)

    f1 = 0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)

    return accuracy, precision, recall, f1


def cross_validate(features, labels, is_numeric, num_trees, settings, num_folds=5):
    folds = make_folds(labels, num_folds)
    all_scores = []

    for test_number in range(num_folds):
        test_rows = folds[test_number]

        train_parts = []
        for other in range(num_folds):
            if other != test_number:
                train_parts.append(folds[other])
        train_rows = np.concatenate(train_parts)

        forest = RandomForest(num_trees, is_numeric, settings)
        forest.train(features[train_rows], labels[train_rows])
        predicted = forest.predict(features[test_rows])
        all_scores.append(get_scores(labels[test_rows], predicted))

    return np.mean(all_scores, axis=0)
