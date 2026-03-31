"""
kfs/train_finetune.py — Stage 2: Fine-tuning KFS SEGMENTATION model

Binary classification:
0 → FAKE
1 → REAL
"""

from ultralytics import YOLO

# 🔧 UPDATE THESE PATHS IF NEEDED
MODEL_PATH = "KFS_SEGMENTATION/stage1_initial/weights/best.pt"
DATA_YAML = "data.yaml"  
# OR use full path if needed:
# DATA_YAML = "C:/Users/acer/OneDrive/Desktop/KFS_FINAL/Merged_Dataset/data.yaml"

#  Load Stage 1 trained model
model = YOLO(MODEL_PATH)

#  Start fine-tuning
model.train(
    # ── Dataset ──────────────────────────────────────────────────────────────
    data=DATA_YAML,

    # ── Training schedule ────────────────────────────────────────────────────
    epochs=200,
    patience=50,

    # ── Image ────────────────────────────────────────────────────────────────
    imgsz=800,

    # ── Batch (reduced for CPU) ─────────────────────────────────────────────
    batch=8,

    # ── Hardware (FIXED FOR YOUR SYSTEM) ────────────────────────────────────
    device="cpu",
    workers=4,
    amp=False,

    # ── Optimizer ───────────────────────────────────────────────────────────
    optimizer="SGD",
    lr0=0.005,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    cos_lr=True,

    # ── Augmentation (CONTROLLED) ───────────────────────────────────────────
    augment=True,

    mosaic=0.5,
    close_mosaic=10,

    mixup=0.05,
    copy_paste=0.1,

    #  RED-ONLY TRAINING
    hsv_h=0.0,
    hsv_s=0.5,
    hsv_v=0.3,

    # small transforms (fine-tuning should be gentle)
    degrees=3.0,
    translate=0.05,
    scale=0.3,
    shear=0.0,
    perspective=0.0003,

    flipud=0.0,
    fliplr=0.5,

    # ── Regularization ───────────────────────────────────────────────────────
    dropout=0.0,

    # ── Validation / Saving ──────────────────────────────────────────────────
    val=True,
    plots=True,
    save=True,

    # ── Output ───────────────────────────────────────────────────────────────
    project="KFS_SEGMENTATION",
    name="stage2_finetuned",
    exist_ok=True,
)

# Final evaluation
metrics = model.val()
print(metrics)