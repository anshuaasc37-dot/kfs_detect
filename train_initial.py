from ultralytics import YOLO

# ── LOAD SEGMENTATION MODEL ─────────────────────────────────────────────
model = YOLO("yolov8s-seg.pt")

# ── TRAINING ────────────────────────────────────────────────────────────
model.train(
    # Dataset
    data="C:/Users/acer/OneDrive/Desktop/KFS_FINAL/data.yaml",

    # Training schedule
    epochs=1,          # FIRST RUN TEST (change to 300 later)
    patience=30,

    # Image + batch (CPU optimized)
    imgsz=640,
    batch=4,

    # Device (FIXED)
    device="cpu",
    workers=2,
    amp=False,         #  disable AMP on CPU

    # Optimizer
    optimizer="SGD",
    lr0=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    cos_lr=True,

    # ── AUGMENTATION ────────────────────────────────────────────────────
    augment=True,
    mosaic=1.0,
    close_mosaic=10,
    mixup=0.1,

    #  RED-FOCUSED TRAINING
    hsv_h=0.0,
    hsv_s=0.5,
    hsv_v=0.3,

    fliplr=0.5,

    # Small real-world robustness
    degrees=5.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0005,

    # Output
    project="KFS_SEGMENTATION",
    name="stage1_initial",
    exist_ok=True,
)

# ── VALIDATION ──────────────────────────────────────────────────────────
metrics = model.val()
print(metrics)
