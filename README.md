# AI Facial Acne Detection & Generative Skin Restoration

A complete **ML pipeline** for detecting facial acne lesions using **YOLOv8** trained on the **ACNE04 dataset**, with automatic skin restoration via **OpenCV Telea inpainting**.

---

## Project Structure

```
Acne_Removal/
├── config/
│   └── data.yaml              # YOLOv8 dataset configuration
├── data/
│   ├── raw/                   # ← Place downloaded ACNE04 dataset here
│   └── processed/             # Auto-generated YOLOv8-format splits
├── notebooks/
│   ├── 01_eda.ipynb           # Dataset exploration & statistics
│   ├── 02_preprocessing.ipynb # Format conversion & splits
│   └── 03_training.ipynb      # Training, evaluation & restoration
├── src/
│   ├── preprocess.py          # ACNE04 → YOLO format converter
│   ├── train.py               # YOLOv8 fine-tuning
│   ├── evaluate.py            # mAP, PR curve, confusion matrix
│   └── infer_restore.py       # Inference + skin restoration
├── runs/                      # Auto-created by Ultralytics (weights, plots)
├── outputs/                   # Evaluation plots & restored images
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download ACNE04 dataset from Kaggle
```bash
# Option A: Kaggle CLI
kaggle datasets download -d ruinesblanche/acne04-dataset
# Extract into data/raw/

# Option B: Download manually from Kaggle and place contents in data/raw/
```
> The ACNE04 dataset contains ~1600 facial images annotated with acne bounding boxes (Pascal VOC XML format).

### 3. Preprocess — convert to YOLO format
```bash
python src/preprocess.py --raw_dir data/raw --out_dir data/processed
```

### 4. Train YOLOv8
```bash
python src/train.py
# Options:
python src/train.py --model yolov8m.pt --epochs 150 --batch 8
```

### 5. Evaluate on test set
```bash
python src/evaluate.py
# Results saved to outputs/eval/ (mAP, PR curve, confusion matrix)
```

### 6. Run inference + skin restoration
```bash
# Single image
python src/infer_restore.py --image path/to/face.jpg

# Entire test set
python src/infer_restore.py --folder data/processed/test/images
```
> Outputs: `*_detected.jpg`, `*_restored.jpg`, `*_comparison.jpg` (3-panel)

---

## Notebook Workflow (Recommended)

Open Jupyter and run notebooks in order:

```bash
cd notebooks
jupyter notebook
```

| Notebook | Purpose |
|----------|---------|
| `01_eda.ipynb` | Dataset exploration, lesion statistics, sample visualisation |
| `02_preprocessing.ipynb` | Run & verify YOLO format conversion |
| `03_training.ipynb` | Train, evaluate, inspect results, run restoration |

---

## AI Pipeline

| Stage | Method |
|-------|--------|
| **Face region** | YOLOv8 trained on full facial images |
| **Acne detection** | Fine-tuned YOLOv8s, pre-trained on COCO |
| **Mask generation** | Bounding box dilation → binary mask |
| **Skin restoration** | `cv2.inpaint` — Telea PDE-based inpainting |
| **Blending** | Gaussian blur within mask region |

---

## Training Configuration

| Parameter | Default | Notes |
|-----------|---------|-------|
| Model | `yolov8s.pt` | Use `yolov8m.pt` for better accuracy |
| Epochs | 100 | Early stopping at patience=20 |
| Image size | 640×640 | Standard YOLO input |
| Batch | 16 | Reduce to 8 if GPU OOM |
| Optimizer | AdamW | Built-in Ultralytics default |
| Augmentation | Mosaic, FlipLR, HSV jitter | Standard YOLO augmentation |

---

## Performance Targets

| Metric | Target |
|--------|--------|
| mAP@0.5 | ≥ 0.60 |
| Precision | ≥ 0.65 |
| Recall | ≥ 0.60 |

---

## Tech Stack

- **Detection:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Restoration:** OpenCV `cv2.inpaint` (Telea algorithm)
- **Data processing:** NumPy, Pillow, scikit-learn
- **Visualisation:** Matplotlib, seaborn

---

## Citation

ACNE04 Dataset:
> Wu, X., et al. "Joint Acne Image Grading and Counting via Label Distribution Learning." ICCV 2019.
