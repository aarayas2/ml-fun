# generate_weights.py
import numpy as np
from breakout_policy import build_weights


def main():
    weights = build_weights()

    expected_shapes = {
        "W1": (600, 32),
        "b1": (32,),
        "W2": (32, 32),
        "b2": (32,),
        "W3": (32, 6),
        "b3": (6,),
    }

    assert set(weights.keys()) == set(expected_shapes.keys()), (
        f"Key mismatch: {set(weights.keys())} vs {set(expected_shapes.keys())}"
    )

    print("=" * 76)
    print(f"{'Tensor':<8} | {'Shape':<10} | {'Dtype':<8} | {'Min':>9} | {'Max':>9} | {'Mean':>9} | {'Nonzero':>8}")
    print("-" * 76)

    total_params = 0
    total_nonzero = 0

    for name in ["W1", "b1", "W2", "b2", "W3", "b3"]:
        arr = weights[name]
        assert arr.shape == expected_shapes[name], (
            f"Shape mismatch for {name}: expected {expected_shapes[name]}, got {arr.shape}"
        )
        assert arr.dtype == np.float32, (
            f"Dtype mismatch for {name}: expected float32, got {arr.dtype}"
        )

        nz = int(np.count_nonzero(arr))
        total_params += arr.size
        total_nonzero += nz

        print(
            f"{name:<8} | {str(arr.shape):<10} | {str(arr.dtype):<8} | "
            f"{arr.min():>9.4f} | {arr.max():>9.4f} | {arr.mean():>9.4f} | "
            f"{nz:>8}/{arr.size:<5}"
        )

    print("-" * 76)
    print(f"Total Parameters: {total_params} | Total Nonzero: {total_nonzero} ({100.0 * total_nonzero / total_params:.2f}%)")
    print("=" * 76)

    output_path = "breakout_weights.npz"
    np.savez(output_path, **weights)
    print(f"Saved verified weights to {output_path}")


if __name__ == "__main__":
    main()