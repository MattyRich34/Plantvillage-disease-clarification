# PlantVillage Plant Disease Classification (CECS 456, Project 3)

Trains and compares two CNNs on PlantVillage (38 classes): a CNN trained from scratch and a fine-tuned ResNet-18. Details are in the project report.

## 1. Setup

Tested with **Python 3.12** on Windows with an NVIDIA GPU. (PyTorch has no builds for Python 3.15 yet.)

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

# Install PyTorch with GPU support FIRST (pick your CUDA version at https://pytorch.org)
# RTX 50-series GPUs need CUDA 12.8 or newer:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Then the other libraries
pip install -r requirements.txt
```

Check the GPU is visible (should print `True`):
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 2. Get the data

1. Download **PlantVillage Dataset** from Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
2. Unzip it anywhere outside this repo.
3. Use the **`color`** folder (38 class subfolders) as `--data-dir` below.

`leaf-map.json` (included) records which photos show the same leaf. It comes from https://github.com/spMohanty/PlantVillage-Dataset (`leaf_grouping/`). If it's missing, download it into this folder:
```bash
curl -L -o leaf-map.json https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf_grouping/leaf-map.json
```

## 3. Run

Run from this folder. Replace the path with your own `color` folder.

```bash
# 1) Leak-free 60/20/20 split (~2 min, run once) -> splits/
python split_data.py --data-dir "C:\path\to\plantvillage dataset\color"

# 2) Train both models (~15 min each on an RTX 5070) -> checkpoints/, results/
python train.py --model cnn    --data-dir "C:\path\to\plantvillage dataset\color"
python train.py --model resnet --data-dir "C:\path\to\plantvillage dataset\color"

# 3) Score each on the test set (~1 min each) -> results/
python evaluate.py --model cnn    --data-dir "C:\path\to\plantvillage dataset\color"
python evaluate.py --model resnet --data-dir "C:\path\to\plantvillage dataset\color"

# 4) Comparison table + validation curves -> results/
python compare.py
```

Troubleshooting:
- Out of GPU memory: add `--batch-size 32` to `train.py`.
- Data loading errors on Windows: add `--workers 0`.
- Training says `device: cpu`: PyTorch was installed without GPU support. Repeat the PyTorch install step in section 1.

## 4. Outputs

| File | Contents |
|---|---|
| `splits/train.csv`, `val.csv`, `test.csv` | Which images are in each split |
| `splits/class_counts.csv` | Images per class in each split |
| `splits/summary.txt` | Duplicate and leaf-grouping statistics |
| `results/<model>_history.csv`, `_curves.png` | Per-epoch loss/accuracy and learning curves |
| `results/<model>_metrics.json` | Test accuracy, macro-F1, weighted-F1 |
| `results/<model>_per_class.csv` | Per-class accuracy (recall), precision, F1 |
| `results/<model>_confusion.png` | Confusion matrix |
| `results/<model>_top_confusions.csv` | Most common mistakes |
| `results/<model>_errors.png` | Most confident wrong predictions |
| `results/comparison.md`, `comparison_curves.png` | Side-by-side model comparison |

Results are reproducible: the split is fixed by `--seed 42` and saved to CSV.

## 5. Files

| File | Purpose |
|---|---|
| `split_data.py` | Builds the leak-free split |
| `datasets.py` | Loads images from the split CSVs, applies augmentation |
| `models.py` | The CNN and ResNet-18 |
| `train.py` | Training loop (Adam, cross-entropy, best epoch by validation accuracy) |
| `evaluate.py` | Test-set metrics and plots |
| `compare.py` | Comparison table |
| `utils.py` | Shared settings (image size, seed, device) |

## Sources

- Dataset: Hughes, D. P., and Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.
- Leaf grouping: https://github.com/spMohanty/PlantVillage-Dataset
- ResNet: He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR. Pretrained weights from torchvision.
