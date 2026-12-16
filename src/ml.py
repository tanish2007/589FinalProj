import numpy as np

# Code copied from the homework (HW1 knn.py, HW4 nn.py / data.py).
# Changes needed for these datasets are marked with "CHANGED".


# ---------------- data helpers (HW4 data.py) ----------------

def normalize(X_train, X_test):
    """Min-max scaling, using only the training data's min and max."""
    mins = X_train.min(axis=0)
    ranges = X_train.max(axis=0) - mins
    ranges[ranges == 0] = 1

    X_train_norm = (X_train - mins) / ranges
    X_test_norm = (X_test - mins) / ranges
    return X_train_norm, X_test_norm


def stratified_folds(y, k):
    """Splits the indices into k folds with the same class proportions."""
    labels = y.ravel()
    folds = [[] for _ in range(k)]

    next_fold = 0
    for label in sorted(set(labels)):
        class_idx = list(np.where(labels == label)[0])
        np.random.shuffle(class_idx)

        for i in class_idx:
            folds[next_fold].append(i)
            next_fold = (next_fold + 1) % k

    return folds


def compute_metrics(y_true, y_pred):
    """Accuracy and F1 score (positive class is 1)."""
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    accuracy = np.mean(y_true == y_pred)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return accuracy, f1


def compute_metrics_multiclass(y_true, y_pred, classes):
    """CHANGED (new): Digits has 10 classes, so F1 is the average of the
    one-vs-rest F1 of every class (macro average). Same formula as above."""
    f1_scores = []
    for c in classes:
        _, f1 = compute_metrics((y_true == c).astype(int), (y_pred == c).astype(int))
        f1_scores.append(f1)
    return np.mean(y_true == y_pred), np.mean(f1_scores)


# ---------------- k-NN (HW1 knn.py) ----------------

def classify_point(X_train, y_train, point, k):

    distance = np.sqrt(((X_train - point) ** 2).sum(axis=1))
    nearest_idx = np.argsort(distance)[:k]
    nearest_labels = y_train[nearest_idx]

    count = {}
    for label in nearest_labels:
        count[label] = count.get(label, 0) + 1

    return max(count, key=count.get)


# ---------------- neural network (HW4 nn.py) ----------------
# thetas[l] holds the weights going into layer l+1: one row per neuron,
# and the first column is the bias weight.

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def add_bias(a):
    return np.hstack([np.ones((a.shape[0], 1)), a])


def init_weights(layers):
    thetas = []
    for i in range(len(layers) - 1):
        thetas.append(np.random.uniform(-1, 1, (layers[i + 1], layers[i] + 1)))
    return thetas


def forward(thetas, X):
    """Returns the network output and the input (with bias) of every layer."""
    a = X
    inputs = []
    for theta in thetas:
        a = add_bias(a)
        inputs.append(a)
        a = sigmoid(a @ theta.T)
    return a, inputs


def instance_costs(output, Y):
    return -np.sum(Y * np.log(output) + (1 - Y) * np.log(1 - output), axis=1)


def cost(thetas, X, Y, lam):
    output, _ = forward(thetas, X)
    penalty = 0
    for theta in thetas:
        penalty += np.sum(theta[:, 1:] ** 2)
    return np.mean(instance_costs(output, Y)) + lam / (2 * len(X)) * penalty


def backprop(thetas, X, Y, lam):
    """Average regularized gradient of every theta matrix."""
    n = len(X)
    output, inputs = forward(thetas, X)

    delta = output - Y
    grads = [None] * len(thetas)
    for l in range(len(thetas) - 1, -1, -1):
        penalty = lam * thetas[l]
        penalty[:, 0] = 0  # the bias weights are not regularized
        grads[l] = (delta.T @ inputs[l] + penalty) / n

        if l > 0:
            a = inputs[l][:, 1:]
            delta = (delta @ thetas[l][:, 1:]) * a * (1 - a)
    return grads


def train(layers, X, Y, lam, alpha, epochs, batch_size):
    """Mini-batch gradient descent. One epoch = one pass over the data."""
    thetas = init_weights(layers)
    n = len(X)

    for _ in range(epochs):
        order = np.random.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            # keeps the penalty the same size as in the full-data cost
            batch_lam = lam * len(batch) / n
            grads = backprop(thetas, X[batch], Y[batch], batch_lam)
            for l in range(len(thetas)):
                thetas[l] = thetas[l] - alpha * grads[l]
    return thetas


def predict(thetas, X):
    output, _ = forward(thetas, X)
    if output.shape[1] == 1:
        return (output >= 0.5).astype(int)   # binary: same as the homework
    return np.argmax(output, axis=1)         # CHANGED: one output neuron per class
