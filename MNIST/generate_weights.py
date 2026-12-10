# generate_weights.py
"""
Compile, verify, and save hand-authored Weight-Space MNIST weights to mnist_weights.npz.
"""
import hashlib
import os
import numpy as np

from mnist_policy import build_weights, forward


EXPECTED_SHAPES = {
    "W1": (784, 32),
    "b1": (32,),
    "W2": (32, 32),
    "b2": (32,),
    "W3": (32, 10),
    "b3": (10,),
}


def verify_weights(weights: dict) -> None:
    assert set(weights.keys()) == set(EXPECTED_SHAPES.keys()), (
        f"Key mismatch: got {set(weights.keys())}, expected {set(EXPECTED_SHAPES.keys())}"
    )
    for name, expected_shape in EXPECTED_SHAPES.items():
        arr = weights[name]
        assert arr.shape == expected_shape, f"{name} shape {arr.shape} != {expected_shape}"
        assert arr.dtype == np.float32, f"{name} dtype {arr.dtype} != float32"
        assert not np.isnan(arr).any(), f"{name} contains NaN"
        assert not np.isinf(arr).any(), f"{name} contains Inf"


def print_summary(weights: dict) -> None:
    print("=" * 82)
    print(
        f"{'Tensor':<8} | {'Shape':<12} | {'Dtype':<8} | "
        f"{'Min':>9} | {'Max':>9} | {'Mean':>9} | {'Nonzero':>13}"
    )
    print("-" * 82)
    total_params = 0
    total_nonzero = 0
    for name in ["W1", "b1", "W2", "b2", "W3", "b3"]:
        arr = weights[name]
        nz = int(np.count_nonzero(arr))
        total_params += arr.size
        total_nonzero += nz
        print(
            f"{name:<8} | {str(arr.shape):<12} | {str(arr.dtype):<8} | "
            f"{float(arr.min()):>9.4f} | {float(arr.max()):>9.4f} | "
            f"{float(arr.mean()):>9.4f} | {nz:>6}/{arr.size:<6}"
        )
    print("-" * 82)
    print(f"Total Parameters: {total_params} | Total Nonzero: {total_nonzero} ({100.0 * total_nonzero / total_params:.1f}%)")
    print("=" * 82)


def main() -> None:
    weights = build_weights()
    verify_weights(weights)
    print_summary(weights)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "mnist_weights.npz")
    np.savez(out_path, **weights)

    # Reload and verify binary artifact + smoke test forward pass
    reloaded_npz = np.load(out_path)
    reloaded = {k: reloaded_npz[k] for k in EXPECTED_SHAPES.keys()}
    verify_weights(reloaded)

    dummy_x = np.zeros((784,), dtype=np.float32)
    dummy_logits = forward(dummy_x, reloaded)
    assert dummy_logits.shape == (10,), f"Smoke test failed: {dummy_logits.shape}"
    assert np.all(np.isfinite(dummy_logits)), "Smoke test returned non-finite logits"

    file_kb = os.path.getsize(out_path) / 1024.0
    with open(out_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    print(f"Saved & verified: {out_path}")
    print(f"File Size: {file_kb:.2f} KB | SHA256: {sha256}")
    print(f"Smoke Test (zero input) logits: {np.round(dummy_logits, 3).tolist()}")


if __name__ == "__main__":
    main()
