import numpy as np


def relu(z):
    return np.maximum(0, z)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def init_params(layer_sizes, seed):
    np.random.seed(seed)
    params = []
    for n, m in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = np.random.randn(n, m) * 0.5
        b = np.zeros(m)
        params.append((W, b))
    return params


def forward(X, params, activation="relu"):
    cache = {"A0": X}
    A = X
    print("Input:", A.shape)
    for i, (W, b) in enumerate(params, start=1):
        Z = A @ W + b
        if i == len(params):
            A = softmax(Z)
        elif activation == "relu":
            A = relu(Z)
        else:
            A = sigmoid(Z)
        cache["Z" + str(i)] = Z
        cache["A" + str(i)] = A
        print(f"Layer {i}: Z {Z.shape}, A {A.shape}")
    return A, cache


layer_sizes = [3, 4, 3, 2]
np.random.seed(7)
X = np.random.rand(6, 3)
params = init_params(layer_sizes, seed=7)

for i, (W, b) in enumerate(params, start=1):
    print(f"Layer {i}: W {W.shape}, b {b.shape}, parameters {W.size + b.size}")

formula_total = sum(n * m + m for n, m in zip(layer_sizes[:-1], layer_sizes[1:]))
actual_total = sum(W.size + b.size for W, b in params)
print("Parameter formula:", formula_total)
print("Actual parameter count:", actual_total)
print("Counts match:", formula_total == actual_total)

for activation in ["relu", "sigmoid"]:
    print("\nHidden activation:", activation)
    probs, cache = forward(X, params, activation)
    print("Probabilities:\n", probs.round(4))
    print("Predicted classes:", probs.argmax(axis=1))
    print("Row sums:", probs.sum(axis=1))
    print("All rows sum to 1:", np.allclose(probs.sum(axis=1), 1))
    zeros = sum(np.count_nonzero(cache[f"A{i}"] == 0)
                for i in range(1, len(params)))
    print("Exactly zero hidden values:", zeros)

print("\nReLU maps nonpositive inputs to exactly zero. "
      "Sigmoid maps finite inputs to values between 0 and 1 mathematically.")
