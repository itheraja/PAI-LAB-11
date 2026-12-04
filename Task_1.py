import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def tanh(z):
    return np.tanh(z)


def relu(z):
    return np.maximum(0, z)


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def tanh_derivative(z):
    return 1 - tanh(z) ** 2


def relu_derivative(z):
    return (np.asarray(z) > 0).astype(int)


def neuron(x, w, b, activation):
    z = np.dot(w, x) + b
    functions = {"sigmoid": sigmoid, "tanh": tanh, "relu": relu}
    return functions[activation](z)


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


x = np.array([0.6, -0.3, 0.8, 0.1])
w = np.array([0.5, 0.9, -0.4, 0.7])
b = -0.2

print("Weighted sum:", np.dot(w, x) + b)
for activation in ["sigmoid", "tanh", "relu"]:
    print(activation, "output:", neuron(x, w, b, activation))

scores = np.array([3.0, 1.0, 0.2, -1.0])
probs = softmax(scores)
shifted = softmax(scores + 100)
print("Softmax:", probs)
print("Sum:", probs.sum())
print("Sum equals 1:", np.isclose(probs.sum(), 1))
print("Shifted softmax:", shifted)
print("Unchanged after adding 100:", np.allclose(probs, shifted))

z = np.linspace(-6, 6, 601)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for label, f, df in [
    ("Sigmoid", sigmoid, sigmoid_derivative),
    ("Tanh", tanh, tanh_derivative),
    ("ReLU", relu, relu_derivative),
]:
    axes[0].plot(z, f(z), label=label)
    axes[1].plot(z, df(z), label=label)
for ax, title, ylabel in zip(
    axes, ["Activation functions", "Activation derivatives"], ["f(z)", "f'(z)"]
):
    ax.set_title(title)
    ax.set_xlabel("z")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.show()
