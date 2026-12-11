import sys
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def add_bias(A):
    # add a column of 1s at the front
    return np.hstack([np.ones((A.shape[0], 1)), A])


def make_weights(layers, rng):
    thetas = []
    for i in range(len(layers) - 1):
        T = rng.uniform(-1, 1, (layers[i + 1], layers[i] + 1))
        thetas.append(T)
    return thetas


def forward(thetas, X):
    a = add_bias(X)
    acts = [a]
    zs = [None]
    for i in range(len(thetas)):
        z = a @ thetas[i].T
        a = sigmoid(z)
        zs.append(z)
        if i < len(thetas) - 1:
            a = add_bias(a)
        acts.append(a)
    return acts, zs


def predict(thetas, X):
    acts, zs = forward(thetas, X)
    return acts[-1]


def cost(thetas, X, Y, lam):
    n = X.shape[0]
    f = predict(thetas, X)
    J = -np.sum(Y * np.log(f) + (1 - Y) * np.log(1 - f)) / n

    total = 0.0
    for T in thetas:
        total = total + np.sum(T[:, 1:] ** 2)
    J = J + lam / (2 * n) * total
    return J


def backprop(thetas, X, Y, lam):
    n = X.shape[0]
    L = len(thetas)
    acts, zs = forward(thetas, X)

    deltas = [None] * L
    deltas[L - 1] = acts[L] - Y
    for l in range(L - 2, -1, -1):
        a = acts[l + 1]
        d = (deltas[l + 1] @ thetas[l + 1]) * a * (1 - a)
        deltas[l] = d[:, 1:]

    grads = []
    for l in range(L):
        D = deltas[l].T @ acts[l]
        penalty = lam * thetas[l]
        penalty[:, 0] = 0
        grads.append((D + penalty) / n)
    return grads, acts, deltas


def train(layers, X, Y, lam, alpha, iterations, batch_size=None, seed=0):
    rng = np.random.default_rng(seed)
    thetas = make_weights(layers, rng)
    n = X.shape[0]
    if batch_size is None:
        batch_size = n

    for it in range(iterations):
        order = rng.permutation(n)
        start = 0
        while start < n:
            idx = order[start:start + batch_size]
            grads, acts, deltas = backprop(thetas, X[idx], Y[idx], lam)
            for l in range(len(thetas)):
                thetas[l] = thetas[l] - alpha * grads[l]
            start = start + batch_size
    return thetas


def num(x, digits=5):
    return format(x, "." + str(digits) + "f")


def vec_str(v):
    text = "["
    first = True
    for x in np.atleast_1d(v):
        if not first:
            text = text + "   "
        text = text + num(x)
        first = False
    return text + "]"


def print_matrix(M, spaces):
    for row in M:
        line = spaces
        for x in row:
            line = line + num(x) + "  "
        print(line)


def read_numbers(text):
    text = text.strip().strip("[]")
    nums = []
    for w in text.split():
        nums.append(float(w))
    return nums


def read_example(path):
    f = open(path)
    lines = f.read().splitlines()
    f.close()

    lam = float(lines[0].split("=")[1])
    layers = []
    for w in lines[2].split("[")[1].split("]")[0].split():
        layers.append(int(w))

    thetas = []
    X = []
    Y = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("Initial Theta"):
            i = i + 1
            rows = []
            while lines[i].strip() != "":
                rows.append(lines[i].split())
                i = i + 1
            thetas.append(np.array(rows, dtype=float))
        elif line.startswith("x:"):
            X.append(read_numbers(line[2:]))
        elif line.startswith("y:"):
            Y.append(read_numbers(line[2:]))
        i = i + 1
    return lam, layers, thetas, np.array(X), np.array(Y)


def verify(path):
    lam, layers, thetas, X, Y = read_example(path)
    n = X.shape[0]
    L = len(layers)
    s1 = "    "
    s2 = "        "
    s3 = "            "

    print("Regularization parameter lambda=" + num(lam, 3))
    print("")
    names = ""
    for k in layers:
        names = names + str(k) + " "
    print("Initializing the network with the following structure (number of neurons per layer): [" + names.strip() + "]")
    print("")
    for k in range(len(thetas)):
        print("Initial Theta" + str(k + 1) + " (the weights of each neuron, including the bias weight, are stored in the rows):")
        print_matrix(thetas[k], s1)
        print("")

    print("")
    print("Training set")
    for i in range(n):
        print(s1 + "Training instance " + str(i + 1))
        print(s2 + "x: " + vec_str(X[i]))
        print(s2 + "y: " + vec_str(Y[i]))

    print("")
    print("--------------------------------------------")
    print("Computing the error/cost, J, of the network")
    for i in range(n):
        acts, zs = forward(thetas, X[i:i + 1])
        print(s1 + "Processing training instance " + str(i + 1))
        print(s1 + "Forward propagating the input " + vec_str(X[i]))
        print(s2 + "a1: " + vec_str(acts[0][0]))
        print("")
        for l in range(1, L):
            print(s2 + "z" + str(l + 1) + ": " + vec_str(zs[l][0]))
            print(s2 + "a" + str(l + 1) + ": " + vec_str(acts[l][0]))
            print("")
        f = acts[L - 1][0]
        print(s2 + "f(x): " + vec_str(f))
        print(s1 + "Predicted output for instance " + str(i + 1) + ": " + vec_str(f))
        print(s1 + "Expected output for instance " + str(i + 1) + ": " + vec_str(Y[i]))
        Ji = -np.sum(Y[i] * np.log(f) + (1 - Y[i]) * np.log(1 - f))
        print(s1 + "Cost, J, associated with instance " + str(i + 1) + ": " + num(Ji, 3))
        print("")
    print("Final (regularized) cost, J, based on the complete training set: " + num(cost(thetas, X, Y, lam)))
    print("")
    print("")

    print("--------------------------------------------")
    print("Running backpropagation")
    for i in range(n):
        grads, acts, deltas = backprop(thetas, X[i:i + 1], Y[i:i + 1], 0.0)
        print(s1 + "Computing gradients based on training instance " + str(i + 1))
        for l in range(L - 2, -1, -1):
            print(s2 + "delta" + str(l + 2) + ": " + vec_str(deltas[l][0]))
        print("")
        for l in range(L - 2, -1, -1):
            print(s2 + "Gradients of Theta" + str(l + 1) + " based on training instance " + str(i + 1) + ":")
            print_matrix(grads[l], s3)
            print("")

    print(s1 + "The entire training set has been processed. Computing the average (regularized) gradients:")
    grads, acts, deltas = backprop(thetas, X, Y, lam)
    for l in range(len(grads)):
        print(s2 + "Final regularized gradients of Theta" + str(l + 1) + ":")
        print_matrix(grads[l], s3)
        print("")


if __name__ == "__main__":
    verify(sys.argv[1])
