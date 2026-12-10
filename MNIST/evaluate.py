# evaluate.py
"""
Benchmark, single-sample debugger, and animated GIF renderer for Weight-Space MNIST.
Mirrors the CLI pattern of atari/breakout/evaluate.py.
"""
import argparse
import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mnist_policy import (
    build_weights,
    forward_with_activations,
    preprocess_image,
    softmax,
)

H1_NAMES = [
    "top_bar", "mid_bar", "bot_bar", "lu_vert", "ru_vert", "ll_vert", "rl_vert",
    "diag_tl_br", "diag_tr_bl", "top_curve", "bot_curve", "top_loop", "bot_loop",
    "zero_hole", "lr_cavity", "center_spine", "open_left", "mid_right_junc",
    "center_cross", "motif_1", "motif_7", "motif_4", "motif_2", "motif_5",
    "total_ink", "top_vs_bot", "left_vs_right", "com_x", "com_y",
    "narrow_core", "diag_quad", "perim_core",
]


def load_or_build_weights(weights_path: str) -> dict:
    if weights_path and os.path.exists(weights_path):
        data = np.load(weights_path)
        return {k: data[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    weights = build_weights()
    np.savez(weights_path, **weights)
    return weights


def load_mnist_test(data_dir: str = "./data"):
    """
    Load MNIST test set ONLY using the FROZEN SPEC 4-tier fallback chain:
      1. torchvision.datasets.MNIST(train=False)
      2. tensorflow.keras.datasets.mnist
      3. sklearn.datasets.fetch_openml('mnist_784')
      4. Local test.csv / train.csv fallback
    Returns: (images_uint8 [N, 28, 28], labels_int64 [N], source_name)
    """
    # 1. Torchvision
    try:
        from torchvision import datasets

        ds = datasets.MNIST(root=data_dir, train=False, download=True)
        images = ds.data.numpy().astype(np.uint8)
        labels = ds.targets.numpy().astype(np.int64)
        return images, labels, "torchvision.datasets.MNIST(train=False)"
    except Exception:
        pass

    # 2. Keras
    try:
        from tensorflow.keras.datasets import mnist as keras_mnist

        _, (x_test, y_test) = keras_mnist.load_data()
        return x_test.astype(np.uint8), y_test.astype(np.int64), "tensorflow.keras.datasets.mnist"
    except Exception:
        pass

    # 3. Scikit-learn OpenML
    try:
        from sklearn.datasets import fetch_openml

        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        x_test = X[60000:].reshape(-1, 28, 28).astype(np.uint8)
        y_test = y[60000:].astype(np.int64)
        return x_test, y_test, "sklearn.datasets.fetch_openml('mnist_784')"
    except Exception:
        pass

    # 4. CSV fallback (Medium/Kaggle format: label, pixel0..pixel783)
    for csv_name in ("test.csv", "mnist_test.csv", "train.csv"):
        csv_path = os.path.join(data_dir, csv_name) if os.path.exists(os.path.join(data_dir, csv_name)) else csv_name
        if os.path.exists(csv_path):
            raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
            labels = raw[:, 0].astype(np.int64)
            images = raw[:, 1:785].reshape(-1, 28, 28).astype(np.uint8)
            return images, labels, f"csv:{csv_path}"

    raise RuntimeError(
        "Could not load MNIST test set. Install torchvision, tensorflow, or scikit-learn, "
        "or place mnist_test.csv / test.csv in the working directory."
    )


def run_benchmark(
    images: np.ndarray,
    labels: np.ndarray,
    weights: dict,
    source_name: str,
    samples: int = 1000,
    seed: int = 0,
    limit: int = None,
    show_failures: bool = False,
) -> None:
    np.random.seed(seed)
    n_total = len(labels)
    n_eval = min(samples, n_total)
    if limit is not None and limit > 0:
        n_eval = min(n_eval, limit)

    indices = np.random.choice(n_total, size=n_eval, replace=False) if n_eval < n_total else np.arange(n_total)

    conf_mat = np.zeros((10, 10), dtype=np.int64)
    correct = 0
    top3_correct = 0
    failures = []
    log_lines = [
        f"Data Source: {source_name} | Test Pool: {n_total} | Evaluated: {n_eval} | Seed: {seed}",
        f"Image Shape: {images.shape[1:]} | Dtype: {images.dtype} | Pixel Range: [{int(images.min())}, {int(images.max())}]",
    ]

    for idx in indices:
        x_flat = preprocess_image(images[idx])
        logits, _, _ = forward_with_activations(x_flat, weights)
        probs = softmax(logits)
        pred = int(np.argmax(logits))
        true_y = int(labels[idx])
        top3 = np.argsort(-logits)[:3]

        conf_mat[true_y, pred] += 1
        if pred == true_y:
            correct += 1
        else:
            failures.append((int(idx), true_y, pred, float(probs[pred])))
        if true_y in top3:
            top3_correct += 1

    acc = 100.0 * correct / max(1, n_eval)
    top3_acc = 100.0 * top3_correct / max(1, n_eval)

    per_digit_acc = {}
    print("\n" + "=" * 72)
    print(f"Weight-Space MNIST Evaluation (No Training) | N={n_eval} | Seed={seed}")
    print(f"Source: {source_name}")
    print("-" * 72)
    print(f"Top-1 Accuracy: {acc:6.2f}% ({correct}/{n_eval})")
    print(f"Top-3 Accuracy: {top3_acc:6.2f}% ({top3_correct}/{n_eval})")
    print("-" * 72)
    print("Per-Digit Accuracy:")
    for d in range(10):
        total_d = int(conf_mat[d].sum())
        corr_d = int(conf_mat[d, d])
        acc_d = (100.0 * corr_d / total_d) if total_d > 0 else 0.0
        per_digit_acc[str(d)] = round(acc_d, 2)
        line = f"  Digit {d}: {acc_d:6.2f}% ({corr_d:3d}/{total_d:3d})"
        print(line)
        log_lines.append(line)

    print("-" * 72)
    print("Confusion Matrix (rows=True, cols=Pred):")
    header = "     " + " ".join(f"{c:4d}" for c in range(10))
    print(header)
    log_lines.append("\nConfusion Matrix:\n" + header)
    for r in range(10):
        row_str = f"  {r}: " + " ".join(f"{conf_mat[r, c]:4d}" for c in range(10))
        print(row_str)
        log_lines.append(row_str)

    if show_failures and failures:
        print("-" * 72)
        print(f"Sample Failures (showing up to 25 of {len(failures)}):")
        for f_idx, t_y, p_y, conf in failures[:25]:
            f_line = f"  TestIdx={f_idx:5d} | True={t_y} | Pred={p_y} | Conf={conf * 100:5.1f}%"
            print(f_line)
            log_lines.append(f_line)
    print("=" * 72)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    results = {
        "data_source": source_name,
        "samples": int(n_eval),
        "seed": int(seed),
        "top1_accuracy": round(acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "correct": int(correct),
        "per_digit_accuracy": per_digit_acc,
        "confusion_matrix": conf_mat.tolist(),
    }
    json_path = os.path.join(out_dir, "eval_results.json")
    log_path = os.path.join(out_dir, "eval_log.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    print(f"Saved: {json_path} and {log_path}")


def run_debug_sample(
    images: np.ndarray,
    labels: np.ndarray,
    weights: dict,
    index: int = None,
    seed: int = 0,
    save_png: str = None,
) -> None:
    np.random.seed(seed)
    if index is None:
        index = int(np.random.randint(0, len(labels)))
    index = int(np.clip(index, 0, len(labels) - 1))

    img = images[index]
    true_y = int(labels[index])
    x_flat = preprocess_image(img)
    logits, h1, h2 = forward_with_activations(x_flat, weights)
    probs = softmax(logits)
    pred = int(np.argmax(logits))
    top3 = np.argsort(-logits)[:3]

    print("=" * 76)
    print(f"DEBUG SAMPLE | Test Index: {index} | True: {true_y} | Pred: {pred} | {'CORRECT' if pred == true_y else 'WRONG'}")
    print("-" * 76)
    print("Top-3 Predictions:")
    for rank, d in enumerate(top3, 1):
        print(f"  #{rank} Digit {d}: logit={logits[d]:+7.2f} | prob={probs[d] * 100:6.2f}%")

    print("-" * 76)
    print("H1 Geometric Detectors (32 units):")
    for i in range(0, 32, 4):
        chunk = " | ".join(f"{i+j:2d}:{H1_NAMES[i+j]:<12s}={h1[i+j]:+.2f}" for j in range(4))
        print("  " + chunk)

    print("-" * 76)
    print("H2 Primary Digit Combiners (0..9):")
    print("  " + " ".join(f"{d}:{h2[d]:+.2f}" for d in range(10)))
    print("H2 Secondary Variant Combiners (10..19):")
    print("  " + " ".join(f"{d}:{h2[10+d]:+.2f}" for d in range(10)))
    print("H2 Pairwise Disambiguators (20..31):")
    print("  " + " ".join(f"P{i}:{h2[20+i]:+.2f}" for i in range(12)))
    print("=" * 76)

    if save_png:
        upscaled = Image.fromarray(img, mode="L").resize((280, 280), resample=Image.NEAREST)
        upscaled.save(save_png)
        print(f"Saved digit PNG to {save_png}")


def render_prediction_frame(
    img_28x28: np.ndarray,
    true_y: int,
    pred_y: int,
    probs: np.ndarray,
    sample_num: int,
    total_samples: int,
) -> Image.Image:
    """Compose a 640x340 frame: 280x280 NEAREST digit (left) + prediction & top-3 bars (right)."""
    W, H = 640, 340
    canvas = Image.new("RGB", (W, H), (22, 25, 34))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Left: 28x28 digit upscaled to 280x280 with NEAREST
    digit_img = Image.fromarray(img_28x28, mode="L").resize((280, 280), resample=Image.NEAREST).convert("RGB")
    canvas.paste(digit_img, (16, 16))
    draw.rectangle([15, 15, 297, 297], outline=(90, 100, 120), width=2)

    # Right panel
    px = 320
    is_correct = pred_y == true_y
    status_text = "CORRECT" if is_correct else "WRONG"
    status_color = (72, 220, 120) if is_correct else (240, 82, 82)

    draw.text((px, 24), f"True: {true_y}", fill=(235, 240, 250), font=font)
    draw.text((px + 120, 24), f"Pred: {pred_y}", fill=(235, 240, 250), font=font)
    draw.rectangle([px, 50, px + 140, 80], fill=(32, 37, 50), outline=status_color, width=2)
    draw.text((px + 14, 60), f"{status_text} ({probs[pred_y] * 100:5.1f}%)", fill=status_color, font=font)

    # Top-3 horizontal softmax probability bar chart
    draw.text((px, 106), "Top-3 Softmax Probabilities:", fill=(180, 192, 215), font=font)
    top3 = np.argsort(-probs)[:3]
    bar_max_w = 210
    for row_i, d in enumerate(top3):
        y0 = 132 + row_i * 48
        p = float(probs[d])
        bar_w = int(round(p * bar_max_w))
        bar_col = (72, 200, 130) if d == true_y else ((90, 165, 245) if row_i == 0 else (120, 132, 160))

        draw.text((px, y0 + 6), f"Digit {d}", fill=(225, 232, 245), font=font)
        draw.rectangle([px + 58, y0, px + 58 + bar_max_w, y0 + 24], fill=(38, 44, 58), outline=(70, 80, 100))
        if bar_w > 0:
            draw.rectangle([px + 58, y0, px + 58 + bar_w, y0 + 24], fill=bar_col)
        draw.text((px + 275, y0 + 6), f"{p * 100:5.1f}%", fill=(220, 228, 240), font=font)

    # Footer
    draw.line([(0, 308), (W, 308)], fill=(55, 62, 80), width=1)
    footer = f"Sample {sample_num} / {total_samples} — Weight-Space MNIST — No Training"
    draw.text((16, 318), footer, fill=(165, 178, 202), font=font)

    return canvas


def run_render_gif(
    images: np.ndarray,
    labels: np.ndarray,
    weights: dict,
    save_gif: str = "mnist_prediction.gif",
    num_gif_samples: int = 20,
    seed: int = 42,
) -> None:
    np.random.seed(seed)
    n_samples = min(num_gif_samples, len(labels))
    chosen = np.random.choice(len(labels), size=n_samples, replace=False)

    frames = []
    correct = 0
    for i, idx in enumerate(chosen, 1):
        img = images[idx]
        true_y = int(labels[idx])
        x_flat = preprocess_image(img)
        logits, _, _ = forward_with_activations(x_flat, weights)
        probs = softmax(logits)
        pred_y = int(np.argmax(logits))
        if pred_y == true_y:
            correct += 1
        frames.append(render_prediction_frame(img, true_y, pred_y, probs, i, n_samples))

    frames[0].save(
        save_gif,
        save_all=True,
        append_images=frames[1:],
        duration=800,
        loop=0,
    )
    print(
        f"Saved animated GIF ({len(frames)} frames, {correct}/{n_samples} correct, "
        f"800ms/frame) to {save_gif}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hand-Authored Weight-Space MNIST MLP")
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_weights.npz"),
    )
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--debug-sample", action="store_true")
    parser.add_argument("--render-gif", action="store_true")
    parser.add_argument("--save-gif", type=str, default="mnist_prediction.gif")
    parser.add_argument("--num-gif-samples", type=int, default=20)
    parser.add_argument("--save-png", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--show-failures", action="store_true")
    args = parser.parse_args()

    weights = load_or_build_weights(args.weights)
    images, labels, source_name = load_mnist_test()

    if args.debug_sample:
        run_debug_sample(images, labels, weights, index=args.index, seed=args.seed, save_png=args.save_png)
    elif args.render_gif:
        run_render_gif(
            images,
            labels,
            weights,
            save_gif=args.save_gif,
            num_gif_samples=args.num_gif_samples,
            seed=args.seed,
        )
    else:
        run_benchmark(
            images,
            labels,
            weights,
            source_name=source_name,
            samples=args.samples,
            seed=args.seed,
            limit=args.limit,
            show_failures=args.show_failures,
        )


if __name__ == "__main__":
    main()
