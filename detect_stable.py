"""
kfs/detect_stable.py — FINAL (Segmentation + Stable + Robocon Ready)

- YOLOv8 segmentation (FAKE vs REAL)
- Temporal smoothing (majority voting)
- Confidence filtering (important)
- Handles detection drop cases
- Optimized for real-time usage

Controls:
    q — quit
"""

import cv2
from collections import deque, Counter
from ultralytics import YOLO

# ── Configuration ─────────────────────────────────────────────────────────────

WEIGHTS = "KFS_SEGMENTATION/stage2_finetuned/weights/best.pt"

SOURCE  = 0   # change to 1 for robot camera
CONF    = 0.60
IOU     = 0.60
IMGSZ   = 640

HISTORY_SIZE        = 5
STABILITY_THRESHOLD = 3
MIN_CONF_FOR_HISTORY = 0.55   # only confident detections enter history

# ── Initialize ────────────────────────────────────────────────────────────────

model = YOLO(WEIGHTS)
history = deque(maxlen=HISTORY_SIZE)

# ── Prediction Stream ─────────────────────────────────────────────────────────

results = model.predict(
    source=SOURCE,
    conf=CONF,
    iou=IOU,
    imgsz=IMGSZ,
    stream=True,
    augment=False,
    max_det=5   # reduce load
)

# ── Main Loop ─────────────────────────────────────────────────────────────────

for r in results:
    frame = r.orig_img.copy()
    display_frame = frame

    detected_this_frame = False

    if r.boxes is not None and len(r.boxes) > 0:
        top_idx = r.boxes.conf.argmax()
        top_conf = float(r.boxes.conf[top_idx])
        cls = int(r.boxes.cls[top_idx])

        #  Only add confident detections
        if top_conf >= MIN_CONF_FOR_HISTORY:
            history.append(cls)
            detected_this_frame = True

    #  Clear history if detection disappears
    if not detected_this_frame:
        history.clear()

    # ── Stability Logic ──────────────────────────────────────────────────────
    if len(history) > 0:
        most_common, count = Counter(history).most_common(1)[0]

        if count >= STABILITY_THRESHOLD:
            display_frame = r.plot()

            label = model.names[most_common]

            #  Clear decision for robot
            decision = "PICK" if label == "REAL" else "IGNORE"

            cv2.putText(display_frame,
                        f"{label} | {decision}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)

    # ── UI Info ──────────────────────────────────────────────────────────────
    cv2.putText(display_frame,
                "STABLE SEGMENTATION MODE",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2)

    cv2.imshow("KFS Stable Detection", display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()