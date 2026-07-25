"""
DAY 5 PROJECT — Multi-Layer Perceptron (MLP) FROM SCRATCH
Goal: Poora neural network -- forward pass, categorical cross-entropy
      loss, backpropagation (chain rule se manual gradients), aur
      weight updates -- SIRF raw NumPy se likhna. Koi PyTorch,
      koi autograd, koi shortcut nahi. Phir real MNIST handwritten
      digits (60,000 training images) pe train karna.
"""

import numpy as np
import gzip
import struct

np.random.seed(42)

# ============================================================
# STEP 1: Real MNIST data load karo (raw idx format se)
# ============================================================
# MNIST files "idx" binary format mein hote hain -- pehle unhein
# parse kar ke NumPy arrays mein convert karna hai.

def load_mnist_images(filepath):
    with gzip.open(filepath, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        buffer = f.read(rows * cols * num_images)
        images = np.frombuffer(buffer, dtype=np.uint8).reshape(num_images, rows * cols)
    return images

def load_mnist_labels(filepath):
    with gzip.open(filepath, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        buffer = f.read(num_labels)
        labels = np.frombuffer(buffer, dtype=np.uint8)
    return labels

print("===== Real MNIST Dataset load ho raha hai... =====")
X_train_full = load_mnist_images('mnist_raw/train-images-idx3-ubyte.gz')
y_train_full = load_mnist_labels('mnist_raw/train-labels-idx1-ubyte.gz')
X_test_full = load_mnist_images('mnist_raw/t10k-images-idx3-ubyte.gz')
y_test_full = load_mnist_labels('mnist_raw/t10k-labels-idx1-ubyte.gz')

print(f"Training images: {X_train_full.shape} (60,000 images, har ek 784 pixels = 28x28)")
print(f"Test images: {X_test_full.shape}")
print(f"Sample labels: {y_train_full[:10]}")

# Poora 60,000 training bohat time lega pure NumPy (bina GPU) ke
# saath -- isliye ek achi-khaasi subset use karte hain jo phir
# bhi robust training deti hai, taake reasonable time mein chale.
n_train = 10000
n_test = 2000
X_train = X_train_full[:n_train]
y_train = y_train_full[:n_train]
X_test = X_test_full[:n_test]
y_test = y_test_full[:n_test]


# ============================================================
# STEP 2: Preprocessing
# ============================================================
# Pixels 0-255 range mein hain -- inhe 0-1 range mein normalize
# karte hain (neural networks normalized input pe behtar train
# hote hain).

X_train = X_train.astype(np.float64) / 255.0
X_test = X_test.astype(np.float64) / 255.0

# Labels ko "one-hot encode" karte hain: digit 3 -> [0,0,0,1,0,0,0,0,0,0]
# Softmax + cross-entropy loss ke liye ye format zaroori hai.
def one_hot_encode(labels, num_classes=10):
    one_hot = np.zeros((labels.shape[0], num_classes))
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot

y_train_onehot = one_hot_encode(y_train)
y_test_onehot = one_hot_encode(y_test)

print(f"\nPreprocessing complete. Training on {n_train} images, testing on {n_test}.")


# ============================================================
# STEP 3: MLP Class -- SCRATCH SE, sirf NumPy
# ============================================================
# Architecture: Input(784) -> Hidden(128, ReLU) -> Output(10, Softmax)

class MLPFromScratch:
    def __init__(self, input_size=784, hidden_size=128, output_size=10, learning_rate=0.1):
        self.lr = learning_rate

        # Weight initialization -- "He initialization" (ReLU ke liye
        # behtar hai) -- taake gradients na bohat chote ho na bohat bade
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    # -------------------- ACTIVATION FUNCTIONS --------------------
    def relu(self, Z):
        return np.maximum(0, Z)

    def relu_derivative(self, Z):
        return (Z > 0).astype(float)

    def softmax(self, Z):
        # Numerical stability ke liye max subtract karte hain
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    # -------------------- FORWARD PASS --------------------
    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1          # Layer 1: linear
        self.A1 = self.relu(self.Z1)              # Layer 1: activation
        self.Z2 = self.A1 @ self.W2 + self.b2     # Layer 2: linear
        self.A2 = self.softmax(self.Z2)           # Layer 2: activation (output)
        return self.A2

    # -------------------- LOSS: Categorical Cross-Entropy --------------------
    def compute_loss(self, y_pred, y_true):
        n = y_true.shape[0]
        epsilon = 1e-12  # log(0) se bachne ke liye
        loss = -np.sum(y_true * np.log(y_pred + epsilon)) / n
        return loss

    # -------------------- BACKWARD PASS: Manual Chain Rule --------------------
    def backward(self, X, y_true, y_pred):
        n = X.shape[0]

        # ----- Output layer gradient -----
        # Softmax + Cross-Entropy ka combined derivative khoobsurat
        # tarike se simplify hota hai: dZ2 = y_pred - y_true
        # (Ye result chain rule se derive hota hai -- calculus mein
        # softmax aur cross-entropy ke gradients aapas mein cancel
        # ho kar ye simple form dete hain)
        dZ2 = (y_pred - y_true) / n

        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # ----- Hidden layer gradient (chain rule aage backward) -----
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.relu_derivative(self.Z1)   # ReLU derivative apply

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # ----- Weights update karo (Gradient Descent) -----
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    # -------------------- TRAINING LOOP --------------------
    def train(self, X, y_onehot, epochs=100, batch_size=64, verbose=True):
        n = X.shape[0]
        loss_history = []

        for epoch in range(epochs):
            # Mini-batch shuffle karo har epoch
            permutation = np.random.permutation(n)
            X_shuffled = X[permutation]
            y_shuffled = y_onehot[permutation]

            epoch_loss = 0
            n_batches = 0

            for i in range(0, n, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]

                y_pred = self.forward(X_batch)
                loss = self.compute_loss(y_pred, y_batch)
                self.backward(X_batch, y_batch, y_pred)

                epoch_loss += loss
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            loss_history.append(avg_loss)

            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch:3d}/{epochs}  --  Loss: {avg_loss:.4f}")

        return loss_history

    def predict(self, X):
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)


# ============================================================
# STEP 4: Model banao aur train karo
# ============================================================
print("\n===== MLP Training shuru ho raha hai (Forward + Backward, sab manual) =====")
model = MLPFromScratch(input_size=784, hidden_size=128, output_size=10, learning_rate=0.1)
loss_history = model.train(X_train, y_train_onehot, epochs=100, batch_size=64)


# ============================================================
# STEP 5: Test set pe evaluate karo
# ============================================================
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

train_accuracy = np.mean(train_predictions == y_train) * 100
test_accuracy = np.mean(test_predictions == y_test) * 100

print(f"\n===== FINAL RESULTS =====")
print(f"Training Accuracy: {train_accuracy:.2f}%")
print(f"Test Accuracy: {test_accuracy:.2f}%")


# ============================================================
# STEP 6: Per-digit accuracy breakdown
# ============================================================
print(f"\n===== Per-Digit Accuracy (Test Set) =====")
for digit in range(10):
    mask = y_test == digit
    digit_accuracy = np.mean(test_predictions[mask] == y_test[mask]) * 100
    print(f"Digit {digit}: {digit_accuracy:.1f}% ({mask.sum()} test samples)")


# ============================================================
# STEP 7: Confusion Matrix (kaunsa digit kis se confuse hota hai)
# ============================================================
confusion = np.zeros((10, 10), dtype=int)
for true_label, pred_label in zip(y_test, test_predictions):
    confusion[true_label, pred_label] += 1

print(f"\n===== Confusion Matrix (rows=actual, columns=predicted) =====")
print("     " + " ".join([f"{i:4d}" for i in range(10)]))
for i in range(10):
    print(f"{i:3d}: " + " ".join([f"{confusion[i,j]:4d}" for j in range(10)]))


# ============================================================
# STEP 8: Visualize a few predictions
# ============================================================
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for idx, ax in enumerate(axes.flat):
    img = X_test[idx].reshape(28, 28)
    ax.imshow(img, cmap='gray')
    pred = test_predictions[idx]
    actual = y_test[idx]
    color = 'green' if pred == actual else 'red'
    ax.set_title(f"Pred: {pred} (Actual: {actual})", color=color)
    ax.axis('off')

plt.tight_layout()
plt.savefig('mnist_predictions.png', dpi=150)
print("\nPlot saved: mnist_predictions.png")


# ============================================================
# STEP 9: Loss curve plot karo
# ============================================================
plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.xlabel('Epoch')
plt.ylabel('Cross-Entropy Loss')
plt.title('Training Loss over Epochs (Manual Backpropagation)')
plt.grid(True, alpha=0.3)
plt.savefig('mnist_loss_curve.png', dpi=150)
print("Plot saved: mnist_loss_curve.png")
