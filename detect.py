"""
kfs/detect.py — FINAL FAST MODE (Segmentation + Red Awareness)

- YOLOv8 segmentation (FAKE vs REAL)
- Single-frame fast inference
- Confidence filtered
- Red square detection (navigation support)
- Decision output: PICK / IGNORE

Use for:
    - Quick testing
    - Fast robot response

Controls:
    q — quit
"""

import cv2
import numpy as np
from ultralytics import YOLO

# ── Configuration ─────────────────────────────────────────────────────────────

WEIGHTS = "KFS_SEGMENTATION/stage2_finetuned/weights/best.pt"

SOURCE  = 0   # change to 1 for robot
CONF    = 0.60
IOU     = 0.60
IMGSZ   = 640

MIN_CONF_DISPLAY = 0.55

#  RED HSV ranges
LOWER_RED_1 = np.array([0, 120, 70])
UPPER_RED_1 = np.array([10, 255, 255])
LOWER_RED_2 = np.array([170, 120, 70])
UPPER_RED_2 = np.array([180, 255, 255])

MIN_CONTOUR_AREA  = 1000
SQUARE_ASPECT_MIN = 0.85
SQUARE_ASPECT_MAX = 1.15

# ── Initialize ────────────────────────────────────────────────────────────────

model = YOLO(WEIGHTS)

results = model.predict(
    source=SOURCE,
    conf=CONF,
    iou=IOU,
    imgsz=IMGSZ,
    stream=True,
    max_det=5   # ⚡ faster
)

# ── Main Loop ─────────────────────────────────────────────────────────────────

for r in results:
    frame = r.orig_img.copy()
    display_frame = frame.copy()

    # ── YOLO SEGMENTATION (REAL vs FAKE) ─────────────────────────────────────
    if r.boxes is not None and len(r.boxes) > 0:
        top_idx = r.boxes.conf.argmax()
        top_conf = float(r.boxes.conf[top_idx])
        cls = int(r.boxes.cls[top_idx])

        if top_conf >= MIN_CONF_DISPLAY:
            display_frame = r.plot()

            label = model.names[cls]
            decision = "PICK" if label == "REAL" else "IGNORE"

            cv2.putText(display_frame,
                        f"{label} | {decision}",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)

    # ──  RED SQUARE DETECTION (NAVIGATION ONLY) ────────────────────────────
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, LOWER_RED_1, UPPER_RED_1)
    mask2 = cv2.inRange(hsv, LOWER_RED_2, UPPER_RED_2)
    mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA:
            continue

        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4:
            continue

        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = float(w) / h

        if SQUARE_ASPECT_MIN < aspect_ratio < SQUARE_ASPECT_MAX:
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(display_frame, "RED NAV",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

    # ── UI ───────────────────────────────────────────────────────────────────
    cv2.putText(display_frame,
                "FAST MODE (NO SMOOTHING)",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2)

    cv2.imshow("KFS Fast Detection", display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()