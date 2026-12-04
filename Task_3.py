import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier


def step(z):
    return 1 if z >= 0 else 0


def train_perceptron(X, y, lr=0.1, epochs=20):
    w = np.zeros(X.shape[1])
    b = 0.0
    for epoch in range(epochs):
        for xi, target in zip(X, y):
            prediction = step(np.dot(w, xi) + b)
            error = target - prediction
            w += lr * error * xi
            b += lr * error
    return w, b


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
gates = {
    "OR": np.array([0, 1, 1, 1]),
    "NAND": np.array([1, 1, 1, 0]),
    "XOR": np.array([0, 1, 1, 0])
}
y = gates["XOR"]

for name, targets in gates.items():
    w, b = train_perceptron(X, targets)
    preds = np.array([step(np.dot(w, xi) + b) for xi in X])
    print(name, "predictions:", preds, "correct:", np.array_equal(preds, targets))

hidden = []
outputs = []
print("\nx1 x2 | OR NAND | XOR Target")
for x1, x2 in X:
    h1 = step(x1 + x2 - 0.5)
    h2 = step(-x1 - x2 + 1.5)
    output = step(h1 + h2 - 1.5)
    hidden.append([h1, h2])
    outputs.append(output)
    print(f" {x1}  {x2} |  {h1}   {h2}   |  {output}     {x1 ^ x2}")

H = np.array(hidden)
print("Hand-built network solves XOR:", np.array_equal(outputs, y))
print("The hidden space is linearly separable by h1 + h2 = 1.5.")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, points, title, xlab, ylab in [
    (axes[0], X, "XOR in input space", "x1", "x2"),
    (axes[1], H, "XOR in hidden space", "h1 (OR)", "h2 (NAND)")
]:
    for cls, color in [(0, "tab:blue"), (1, "tab:orange")]:
        ax.scatter(points[y == cls, 0], points[y == cls, 1],
                   color=color, label=f"Class {cls}", s=100)
    ax.set(xlabel=xlab, ylabel=ylab, title=title,
           xlim=(-0.2, 1.2), ylim=(-0.2, 1.2), xticks=[0, 1], yticks=[0, 1])
    ax.grid(alpha=0.3)
    ax.legend()
axes[1].annotate("(two samples)", (1, 1), xytext=(-75, -20), textcoords="offset points")
line = np.linspace(0.3, 1.2, 100)
axes[1].plot(line, 1.5 - line, "k--")
plt.tight_layout()

print("\nMLP experiments:")
results = {}
for size in [(2,), (4,)]:
    successes = 0
    for seed in range(10):
        model = MLPClassifier(hidden_layer_sizes=size, activation="tanh",
                              solver="lbfgs", max_iter=1000, random_state=seed)
        model.fit(X, y)
        predictions = model.predict(X)
        correct = np.array_equal(predictions, y)
        successes += int(correct)
        print(f"Hidden {size}, seed {seed}: {predictions}, solved={correct}")
    results[size] = successes
    print(f"{size}: {successes}/10 successful runs")

if results[(4,)] > results[(2,)]:
    print("Four hidden neurons solved XOR more consistently in these trials.")
elif results[(4,)] < results[(2,)]:
    print("Two hidden neurons solved XOR more often in these trials.")
else:
    print("Both architectures solved XOR equally often in these trials.")
print("Both sizes have enough capacity, but initialization affects training.")
plt.show()
