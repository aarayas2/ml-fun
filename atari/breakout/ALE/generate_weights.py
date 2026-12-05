# generate_weights.py
import os
import numpy as np
from breakout_policy import build_weights, forward

def main():
    weights = build_weights()

    expected_shapes = {
        "W1": (1024, 64),
        "b1": (64,),
        "W2": (64, 32),
        "b2": (32,),
        "W3": (32, 4),
        "b3": (4,),
    }

    assert set(weights.keys()) == set(expected_shapes.keys()), "Key mismatch"

    print("=" * 78)
    print(f"{'Tensor':<8} | {'Shape':<12} | {'Dtype':<8} | {'Min':>9} | {'Max':>9} | {'Mean':>9} | {'Nonzero':>10}")
    print("-" * 78)

    total_params = 0
    total_nonzero = 0

    for name in ["W1", "b1", "W2", "b2", "W3", "b3"]:
        arr = weights[name]
        assert arr.shape == expected_shapes[name]
        assert arr.dtype == np.float32

        nz = int(np.count_nonzero(arr))
        total_params += arr.size
        total_nonzero += nz

        print(
            f"{name:<8} | {str(arr.shape):<12} | {str(arr.dtype):<8} | "
            f"{arr.min():>9.4f} | {arr.max():>9.4f} | {arr.mean():>9.4f} | "
            f"{nz:>5}/{arr.size:<5}"
        )

    print("-" * 78)
    print(f"Total Parameters: {total_params} | Total Nonzero: {total_nonzero}")
    print("=" * 78)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(out_dir, "breakout_weights.npz")
    np.savez(output_path, **weights)
    print(f"Saved verified weights to {output_path}")

if __name__ == "__main__":
    main()
