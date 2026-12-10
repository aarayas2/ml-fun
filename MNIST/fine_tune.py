# fine_tune.py
"""
Warm-Start Pure-NumPy Fine-Tuning for Weight-Space MNIST (Approach #2).

Starts directly from the hand-authored geometric weights (`mnist_weights.npz`),
softens the saturated H2/W3 gains so tanh gradients flow cleanly through all
three layers (W1, W2, W3), and runs a few epochs of pure-NumPy mini-batch Adam
on the MNIST training set.

No PyTorch autograd/optimizer is used — only pure NumPy forward & backprop.
"""
import argparse
import hashlib
import os
import time
import numpy as np

from mnist_policy import (
    build_weights,
    forward_with_activations,
    softmax,
)


def load_mnist_splits(data_dir: str = "./data"):
    """
    Load MNIST train + test splits using the 4-tier fallback chain:
      1. torchvision.datasets.MNIST
      2. tensorflow.keras.datasets.mnist
      3. sklearn.datasets.fetch_openml('mnist_784')
      4. Local CSV fallback (train.csv / test.csv)
    Returns: (x_train [N, 784] float32, y_train [N] int64,
              x_test  [M, 784] float32, y_test  [M] int64, source_name)
    """
    # 1. Torchvision
    try:
        from torchvision import datasets

        tr = datasets.MNIST(root=data_dir, train=True, download=True)
        te = datasets.MNIST(root=data_dir, train=False, download=True)
        x_tr = tr.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        y_tr = tr.targets.numpy().astype(np.int64)
        x_te = te.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        y_te = te.targets.numpy().astype(np.int64)
        return x_tr, y_tr, x_te, y_te, "torchvision.datasets.MNIST"
    except Exception:
        pass

    # 2. Keras
    try:
        from tensorflow.keras.datasets import mnist as keras_mnist

        (x_tr, y_tr), (x_te, y_te) = keras_mnist.load_data()
        x_tr = x_tr.reshape(-1, 784).astype(np.float32) / 255.0
        x_te = x_te.reshape(-1, 784).astype(np.float32) / 255.0
        return x_tr, y_tr.astype(np.int64), x_te, y_te.astype(np.int64), "tensorflow.keras.datasets.mnist"
    except Exception:
        pass

    # 3. Scikit-learn OpenML
    try:
        from sklearn.datasets import fetch_openml

        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        X = X.astype(np.float32) / 255.0
        y = y.astype(np.int64)
        return X[:60000], y[:60000], X[60000:], y[60000:], "sklearn.datasets.fetch_openml('mnist_784')"
    except Exception:
        pass

    # 4. CSV fallback
    for tr_name, te_name in (("mnist_train.csv", "mnist_test.csv"), ("train.csv", "test.csv")):
        if os.path.exists(tr_name) and os.path.exists(te_name):
            raw_tr = np.loadtxt(tr_name, delimiter=",", skiprows=1)
            raw_te = np.loadtxt(te_name, delimiter=",", skiprows=1)
            x_tr = raw_tr[:, 1:785].astype(np.float32) / 255.0
            y_tr = raw_tr[:, 0].astype(np.int64)
            x_te = raw_te[:, 1:785].astype(np.float32) / 255.0
            y_te = raw_te[:, 0].astype(np.int64)
            return x_tr, y_tr, x_te, y_te, f"csv:{tr_name}+{te_name}"

    raise RuntimeError(
        "Could not load MNIST train/test splits. Install torchvision, tensorflow, or scikit-learn."
    )


def evaluate_accuracy(X: np.ndarray, y: np.ndarray, weights: dict, batch_size: int = 1024):
    """Compute (top1_acc_pct, top3_acc_pct, mean_cross_entropy_loss) in pure NumPy."""
    n = len(y)
    correct1 = 0
    correct3 = 0
    total_loss = 0.0

    for start in range(0, n, batch_size):
        xb = X[start : start + batch_size]
        yb = y[start : start + batch_size]
        logits, _, _ = forward_with_activations(xb, weights)
        probs = softmax(logits)

        preds = np.argmax(logits, axis=1)
        correct1 += int(np.sum(preds == yb))

        top3 = np.argsort(-logits, axis=1)[:, :3]
        correct3 += int(np.sum(np.any(top3 == yb[:, None], axis=1)))

        p_true = np.clip(probs[np.arange(len(yb)), yb], 1e-12, 1.0)
        total_loss += float(-np.sum(np.log(p_true)))

    return 100.0 * correct1 / n, 100.0 * correct3 / n, total_loss / n


def soften_for_warm_start(weights: dict, h2_scale: float = 0.15, w3_scale: float = 0.10) -> dict:
    """
    Scale down the high-gain saturated H2/W3 weights while keeping W1 untouched.
    Preserves the exact geometric direction of every hand-authored circuit while
    bringing tanh(z2) back into its linear/differentiable regime so gradients flow
    cleanly into W1, W2, and W3 from Step 1.
    """
    w = {k: v.astype(np.float32).copy() for k, v in weights.items()}
    w["W2"] *= np.float32(h2_scale)
    w["b2"] *= np.float32(h2_scale)
    w["W3"] *= np.float32(w3_scale)
    w["b3"] *= np.float32(w3_scale)
    return w


def warm_start_finetune(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    base_weights: dict,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 0.005,
    w1_lr_mult: float = 0.5,
    h2_scale: float = 0.15,
    w3_scale: float = 0.10,
    l2_anchor_w1: float = 1e-4,
    seed: int = 0,
) -> dict:
    """
    Pure-NumPy mini-batch Adam fine-tuning starting from hand-authored weights.
    """
    rng = np.random.default_rng(seed)
    w1_orig = base_weights["W1"].astype(np.float32).copy()
    weights = soften_for_warm_start(base_weights, h2_scale=h2_scale, w3_scale=w3_scale)

    keys = ("W1", "b1", "W2", "b2", "W3", "b3")
    m = {k: np.zeros_like(weights[k], dtype=np.float32) for k in keys}
    v = {k: np.zeros_like(weights[k], dtype=np.float32) for k in keys}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    acc0, top3_0, loss0 = evaluate_accuracy(x_test, y_test, base_weights)
    accs, top3_s, losss = evaluate_accuracy(x_test, y_test, weights)
    print("=" * 78)
    print(f"Baseline Hand-Authored (raw)      | Test Top-1: {acc0:6.2f}% | Top-3: {top3_0:6.2f}% | Loss: {loss0:.4f}")
    print(f"Warm-Start Softened (epoch 0)     | Test Top-1: {accs:6.2f}% | Top-3: {top3_s:6.2f}% | Loss: {losss:.4f}")
    print("-" * 78)

    n_train = len(y_train)
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            bsz = len(yb)

            # --- Forward pass ---
            z1 = np.dot(xb, weights["W1"]) + weights["b1"]
            h1 = np.tanh(z1)
            z2 = np.dot(h1, weights["W2"]) + weights["b2"]
            h2 = np.tanh(z2)
            logits = np.dot(h2, weights["W3"]) + weights["b3"]
            probs = softmax(logits)

            # Cross-entropy loss
            p_true = np.clip(probs[np.arange(bsz), yb], 1e-12, 1.0)
            epoch_loss += float(-np.mean(np.log(p_true)))
            n_batches += 1

            # --- Backward pass (exact analytical gradients in pure NumPy) ---
            dlogits = probs.copy()
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= np.float32(bsz)

            grads = {}
            grads["W3"] = np.dot(h2.T, dlogits)
            grads["b3"] = np.sum(dlogits, axis=0)

            dh2 = np.dot(dlogits, weights["W3"].T)
            dz2 = dh2 * (1.0 - h2 * h2)
            grads["W2"] = np.dot(h1.T, dz2)
            grads["b2"] = np.sum(dz2, axis=0)

            dh1 = np.dot(dz2, weights["W2"].T)
            dz1 = dh1 * (1.0 - h1 * h1)
            grads["W1"] = np.dot(xb.T, dz1)
            if l2_anchor_w1 > 0.0:
                grads["W1"] += np.float32(l2_anchor_w1) * (weights["W1"] - w1_orig)
            grads["b1"] = np.sum(dz1, axis=0)

            # --- Pure-NumPy Adam update (with gentler LR multiplier on W1/b1) ---
            step += 1
            bc1 = np.float32(1.0 - beta1 ** step)
            bc2 = np.float32(1.0 - beta2 ** step)

            for k in keys:
                g = np.clip(grads[k], -5.0, 5.0).astype(np.float32)
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / bc1
                v_hat = v[k] / bc2
                step_lr = lr * w1_lr_mult if k in ("W1", "b1") else lr
                weights[k] -= np.float32(step_lr) * m_hat / (np.sqrt(v_hat) + eps)

        tr_acc, _, _ = evaluate_accuracy(x_train[:10000], y_train[:10000], weights)
        te_acc, te_top3, te_loss = evaluate_accuracy(x_test, y_test, weights)
        elapsed = time.time() - t_start
        print(
            f"Epoch {epoch:2d}/{epochs} ({elapsed:5.1f}s) | "
            f"Train Loss: {epoch_loss / n_batches:.4f} | Train Acc: {tr_acc:6.2f}% | "
            f"Test Top-1: {te_acc:6.2f}% | Top-3: {te_top3:6.2f}% | Test Loss: {te_loss:.4f}"
        )

    print("=" * 78)
    return weights


def print_weight_drift(base_weights: dict, new_weights: dict) -> None:
    """Report how much each layer moved from the hand-authored initialization."""
    print("Weight Drift vs. Hand-Authored Base:")
    print(f"  {'Tensor':<6} | {'Shape':<11} | {'Base L2':>9} | {'New L2':>9} | {'CosSim':>8} | {'Max|New|':>8}")
    print("  " + "-" * 66)
    for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
        a = base_weights[k].ravel().astype(np.float64)
        b = new_weights[k].ravel().astype(np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        cos = float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
        print(f"  {k:<6} | {str(base_weights[k].shape):<11} | {na:9.3f} | {nb:9.3f} | {cos:8.4f} | {float(np.max(np.abs(b))):8.3f}")


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Warm-Start Pure-NumPy Fine-Tuning for Weight-Space MNIST")
    parser.add_argument("--base-weights", type=str, default=os.path.join(out_dir, "mnist_weights.npz"))
    parser.add_argument("--output", type=str, default=os.path.join(out_dir, "mnist_weights_finetuned.npz"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--w1-lr-mult", type=float, default=0.5, help="LR scale on hand-authored W1/b1")
    parser.add_argument("--h2-scale", type=float, default=0.15, help="Soften saturated W2/b2 before fine-tuning")
    parser.add_argument("--w3-scale", type=float, default=0.10, help="Soften W3/b3 logits before fine-tuning")
    parser.add_argument("--l2-anchor-w1", type=float, default=1e-4, help="Gentle L2 anchor toward hand-authored W1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if os.path.exists(args.base_weights):
        npz = np.load(args.base_weights)
        base_weights = {k: npz[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        print(f"Loaded hand-authored base weights from: {args.base_weights}")
    else:
        base_weights = build_weights()
        print("Built hand-authored base weights from mnist_policy.build_weights()")

    x_train, y_train, x_test, y_test, source_name = load_mnist_splits()
    print(f"Loaded MNIST via {source_name} | Train: {len(y_train)} | Test: {len(y_test)}")

    finetuned = warm_start_finetune(
        x_train,
        y_train,
        x_test,
        y_test,
        base_weights,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        w1_lr_mult=args.w1_lr_mult,
        h2_scale=args.h2_scale,
        w3_scale=args.w3_scale,
        l2_anchor_w1=args.l2_anchor_w1,
        seed=args.seed,
    )

    print_weight_drift(base_weights, finetuned)

    # Verify finite float32 tensors and save
    for k, arr in finetuned.items():
        assert arr.dtype == np.float32, f"{k} dtype {arr.dtype} != float32"
        assert np.all(np.isfinite(arr)), f"{k} contains NaN/Inf"

    np.savez(args.output, **finetuned)
    with open(args.output, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    print(f"\nSaved fine-tuned weights: {args.output} ({os.path.getsize(args.output)/1024:.2f} KB)")
    print(f"SHA256: {sha256}")
    print("\nNext steps:")
    print(f"  python evaluate.py --weights {os.path.basename(args.output)} --samples 1000 --seed 0 --show-failures")
    print(f"  python evaluate.py --weights {os.path.basename(args.output)} --render-gif --save-gif mnist_prediction_finetuned.gif --num-gif-samples 20 --seed 42")


if __name__ == "__main__":
    main()
