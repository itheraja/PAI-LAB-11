import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


digits = load_digits()
X, y = digits.data, digits.target
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", len(np.unique(y)))

fig, axes = plt.subplots(1, 5, figsize=(10, 2.5))
for i, ax in enumerate(axes):
    ax.imshow(digits.images[i], cmap="gray")
    ax.set_title(f"Label: {y[i]}")
    ax.axis("off")
plt.tight_layout()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

architectures = [(10,), (64,), (128, 64), (256, 128, 64)]
models = {}
print("\nModel comparison:")
for architecture in architectures:
    model = MLPClassifier(hidden_layer_sizes=architecture,
                          max_iter=500, random_state=42)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    accuracy = accuracy_score(y_test, model.predict(X_test))
    count = sum(W.size + b.size
                for W, b in zip(model.coefs_, model.intercepts_))
    print(f"{architecture}: Accuracy={accuracy:.4f}, "
          f"Parameters={count}, Training time={elapsed:.3f}s")
    models[architecture] = model

model = models[(128, 64)]
print("\nInspecting the (128, 64) model:")
for i, (W, b) in enumerate(zip(model.coefs_, model.intercepts_), start=1):
    print(f"Layer {i}: W={W.shape}, b={b.shape}")
print("Data flow: 64 -> 128 -> 64 -> 10")


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def manual_predict_proba(X, model):
    A = X
    for i, (W, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        Z = A @ W + b
        if i < len(model.coefs_) - 1:
            A = np.maximum(0, Z)
        else:
            A = softmax(Z)
    return A


manual = manual_predict_proba(X_test[:5], model)
sklearn_probs = model.predict_proba(X_test[:5])
print("\nManual probabilities:\n", manual.round(5))
print("\nScikit-learn probabilities:\n", sklearn_probs.round(5))
print("Match:", np.allclose(manual, sklearn_probs))
plt.show()
