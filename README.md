# Multi-Layer Perceptron — From Scratch (MNIST)

A complete feedforward neural network built using **only raw NumPy arrays** — no PyTorch, no TensorFlow, no automatic differentiation. Every forward pass, loss calculation, and gradient in the backward pass is derived and implemented manually using the chain rule, then trained on the real **MNIST handwritten digit dataset**.

## What This Project Does

- Parses the original MNIST binary (IDX) file format manually using Python's `struct` and `gzip` modules
- Implements a 2-layer MLP (784 → 128 → 10) with ReLU and Softmax activations, written entirely from scratch
- Manually derives and implements the **categorical cross-entropy loss**
- Manually derives and implements **backpropagation** via the chain rule — no `autograd`, no `.backward()`
- Trains using mini-batch gradient descent on 10,000 real MNIST images
- Evaluates with per-digit accuracy breakdown and a full confusion matrix
- Visualizes sample predictions and the training loss curve

## Why Build This From Scratch?

Frameworks like PyTorch hide the backward pass behind a single `.backward()` call. Deriving and implementing it manually — matrix shapes, the softmax + cross-entropy gradient simplification, and the chain rule flowing back through each layer — builds a much deeper understanding of *why* networks train the way they do, and *why* they sometimes fail (vanishing/exploding gradients, poor initialization, etc.).

## Architecture

```
Input (784 pixels) → Linear → ReLU → Linear → Softmax → Output (10 classes)
```

## Results

| Metric | Value |
|---|---|
| Training samples | 10,000 |
| Test samples | 2,000 |
| Training Accuracy | 100.00% |
| Test Accuracy | 94.50% |
| Hardest digit to classify | 8 (90.6% accuracy) |
| Easiest digit to classify | 0 (98.3% accuracy) |

## Tech Stack

- Python
- NumPy (only — no ML frameworks for the core network)
- Matplotlib (visualization)

## Setup

```bash
pip install numpy matplotlib
python main.py
```

**Note:** The `mnist_raw/` folder (containing the 4 gzipped IDX files) must be in the same directory as the script.

## Output

Running the script prints the full training log (loss per epoch), final accuracy, a per-digit accuracy breakdown, and a 10×10 confusion matrix to the console. It also saves two visualizations: `mnist_predictions.png` (sample digit predictions) and `mnist_loss_curve.png` (training loss convergence).

---

*Part of a self-driven 60-day AI/ML Engineering learning journey, focused on implementing deep learning fundamentals from first principles before relying on high-level frameworks.*
