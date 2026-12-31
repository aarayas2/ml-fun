# generate_weights.py
"""
Builds, verifies, and exports the hand-authored 43 -> 31 -> 5 Weight-Space MLP
for real NES Super Mario Bros. to mario_weights.npz (Stage 179).
"""
import os
import numpy as np
from mario_policy import build_weights


def verify_weights(weights: dict):
    expected_shapes = {
        "W1": (43, 31),
        "b1": (31,),
        "W2": (31, 5),
        "b2": (5,),
    }
    total_params = 0
    total_nonzero = 0
    print("=" * 76)
    print(f"{'Tensor':<8} | {'Shape':<10} | {'Dtype':<8} | {'Min':>9} | {'Max':>9} | {'Nonzero':>10}")
    print("-" * 76)
    for k, shape in expected_shapes.items():
        arr = weights[k]
        assert arr.shape == shape, f"{k} shape mismatch: {arr.shape} != {shape}"
        assert arr.dtype == np.float32, f"{k} dtype mismatch: {arr.dtype}"
        assert np.all(np.isfinite(arr)), f"{k} contains NaN/Inf"
        nz = int(np.count_nonzero(arr))
        total_params += arr.size
        total_nonzero += nz
        print(
            f"{k:<8} | {str(arr.shape):<10} | {str(arr.dtype):<8} | "
            f"{arr.min():9.3f} | {arr.max():9.3f} | {nz:>4}/{arr.size:<5}"
        )
    print("-" * 76)
    print(f"Total Parameters: {total_params} | Total Nonzero: {total_nonzero} ({100.0 * total_nonzero / total_params:.1f}%)")
    print("=" * 76)


def main():
    weights = build_weights()
    verify_weights(weights)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mario_weights.npz")
    np.savez(out_path, **weights)
    print(f"Saved verified weights to {out_path}")


if __name__ == "__main__":
    main()
