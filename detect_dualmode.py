# ── Mode 1: YOLO segmentation + smoothing ────────────────────────────────
if mode == 1:
    results = model.predict(
        source=frame,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        verbose=False,
    )
    r = results[0]

    if r.boxes is not None and len(r.boxes) > 0:
        top_idx = r.boxes.conf.argmax()
        top_conf = float(r.boxes.conf[top_idx])
        cls = int(r.boxes.cls[top_idx])

        #  Confidence filter (IMPORTANT)
        if top_conf > 0.55:
            history.append(cls)

        if len(history) > 0:
            most_common = Counter(history).most_common(1)[0][0]

            if history.count(most_common) >= STABILITY_THRESHOLD:
                display_frame = r.plot()

                label = model.names[most_common]
                decision = "PICK" if label == "REAL" else "IGNORE"

                cv2.putText(display_frame,
                            f"{label} | {decision}",
                            (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2)

    cv2.putText(display_frame, "MODE 1: YOLO SEGMENTATION",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)