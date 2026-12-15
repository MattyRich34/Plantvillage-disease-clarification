"""
evaluate.py - score a trained model on the TEST set (done once, at the end).

Produces everything the report's Measurement and Results sections need:
  results/<model>_metrics.json            accuracy, macro-F1, weighted-F1, timing
  results/<model>_per_class.csv           precision / recall / F1 per class
  results/<model>_confusion.png           38x38 confusion matrix (row-normalized)
  results/<model>_top_confusions.csv      most common (true -> predicted) mistakes
  results/<model>_errors.png              most confident wrong predictions

USAGE
-----
  python evaluate.py --model cnn    --data-dir ".../color"
  python evaluate.py --model resnet --data-dir ".../color"
"""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets import PlantCSV
from models import build_model, count_params
from utils import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, get_device


# ---------------------------------------------------------------------------
# Test transform (same as val/test in datasets.py: resize, no augmentation)
# ---------------------------------------------------------------------------

def eval_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(model, loader, device):
    """Return (labels, predictions, confidence of the prediction, seconds)."""
    model.eval()  # eval mode: dropout OFF
    labels, preds, confs = [], [], []
    start = time.time()
    for images, y in loader:
        logits = model(images.to(device))
        probs = torch.softmax(logits.float(), dim=1)  # softmax only to SHOW confidence
        conf, pred = probs.max(dim=1)
        labels.append(y)
        preds.append(pred.cpu())
        confs.append(conf.cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()  # wait for the GPU to finish so the timing is accurate
    secs = time.time() - start
    return (torch.cat(labels).numpy(), torch.cat(preds).numpy(),
            torch.cat(confs).numpy(), secs)


def short(name):
    """'Tomato___Early_blight' -> 'Tomato: Early blight' (readable plot labels)."""
    plant, _, disease = name.partition("___")
    return f"{plant.replace('_', ' ')}: {disease.replace('_', ' ')}"


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_confusion(cm, classes, title, out_path):
    """Row-normalized: each row shows where that true class's images went."""
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels([short(c) for c in classes], rotation=90, fontsize=7)
    ax.set_yticklabels([short(c) for c in classes], fontsize=7)
    ax.set(xlabel="predicted class", ylabel="true class", title=title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of true class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_errors(rows, data_dir, labels, preds, confs, classes, out_path, k=12):
    """Grid of the k most confident WRONG predictions (the most telling errors)."""
    wrong = np.where(labels != preds)[0]
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-confs[wrong])][:k]
    cols = 4
    rows_n = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 3.2, rows_n * 3.6))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
        ax.imshow(Image.open(Path(data_dir) / rows[i]["path"]).convert("RGB"))
        ax.set_title(f"true: {short(classes[labels[i]])}\npred: {short(classes[preds[i]])}"
                     f"\nconf {confs[i]:.2f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet"], required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    ckpt = torch.load(Path("checkpoints") / f"{args.model}_best.pt", map_location=device)
    classes = ckpt["classes"]
    model = build_model(args.model, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    print(f"Loaded {args.model} from epoch {ckpt['epoch']} (val acc {ckpt['val_acc']:.4f})")

    # ---- Test set (used once, here) ----------------------------------------
    test_ds = PlantCSV(Path(args.splits_dir) / "test.csv", args.data_dir,
                       eval_transform(IMG_SIZE[args.model]))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers)
    labels, preds, confs, secs = predict(model, test_loader, device)
    n = len(labels)
    acc = float((labels == preds).mean())
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    weighted_f1 = float(f1_score(labels, preds, average="weighted"))
    print(f"TEST  accuracy {acc:.4f} | macro-F1 {macro_f1:.4f} | weighted-F1 {weighted_f1:.4f}")

    out = Path("results")
    out.mkdir(exist_ok=True)

    # Per-class precision / recall / F1
    report = classification_report(labels, preds, labels=range(len(classes)),
                                   target_names=classes, output_dict=True, zero_division=0)
    with open(out / f"{args.model}_per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        # Per-class accuracy (as in the Fashion-MNIST lab) = recall for that class:
        # of the test images that truly are class c, the fraction predicted as c.
        w.writerow(["class", "accuracy (recall)", "precision", "f1", "support"])
        for c in classes:
            r = report[c]
            w.writerow([c, f"{r['recall']:.4f}", f"{r['precision']:.4f}",
                        f"{r['f1-score']:.4f}", int(r["support"])])

    # Confusion matrix + the most common mistakes
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))
    plot_confusion(cm, classes, f"{args.model} - test confusion matrix (row-normalized)",
                   out / f"{args.model}_confusion.png")
    pairs = Counter((classes[t], classes[p]) for t, p in zip(labels, preds) if t != p)
    with open(out / f"{args.model}_top_confusions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true", "predicted", "count"])
        for (t, p), c in pairs.most_common(15):
            w.writerow([t, p, c])

    plot_errors(test_loader.dataset.rows, args.data_dir, labels, preds, confs, classes,
                out / f"{args.model}_errors.png")

    metrics = {
        "model": args.model,
        "parameters": count_params(model),
        "best_epoch": ckpt["epoch"],
        "val_accuracy": ckpt["val_acc"],
        "val_macro_f1": ckpt["val_f1"],
        "test_images": n,
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1,
        "test_errors": int((labels != preds).sum()),
        "ms_per_image": round(secs / n * 1000, 3),
    }

    (out / f"{args.model}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Wrote results to {out}/")


if __name__ == "__main__":
    main()
