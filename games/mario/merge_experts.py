# merge_experts.py
"""
Merges your trained World 3 ES experts (Overworld 3-1/3-2, Athletic 3-3, Castle 3-4)
with the analytical base MLP into a single unified mario_weights_all.npz file.
Worlds 1 & 2 automatically run the pure analytical base (zero interference).
"""
import numpy as np
from evaluate import load_or_build_weights


def main():
    w_ow = load_or_build_weights("mario_weights_stage99_es_v2.npz")  # 3-1* & 3-2*
    w_ath = load_or_build_weights("mario_weights_stage100_all.npz")  # 3-3*
    w_cst = load_or_build_weights("mario_weights_es_v2.npz")         # 3-4*

    merged = {k: w_ow[k] for k in ("W1", "b1", "W2", "b2")}
    for k in ("W1_res", "b1_res", "W2_res", "b2_res", "res_scale"):
        merged[k] = w_ow[k]
        merged[f"{k}_athletic"] = w_ath[f"{k}_athletic"]
        merged[f"{k}_castle"] = w_cst[k]

    np.savez("mario_weights_all.npz", **merged)
    print("Saved unified mario_weights_all.npz (Worlds 1-2 pure base + World 3 routed experts).")


if __name__ == "__main__":
    main()
