"""
ARK Perception - Task 2.2 (Phase 3): Hybrid Edge Pipeline for Smart Meter Reading
--------------------------------------------------------------------------------
Architecture:
  - Mode A (Lock-On): Runs the INT8 quantized YOLO LiteRT (.tflite) model ONCE
    at startup to detect digit bounding boxes and store their fixed pixel coords.
  - Mode B (Fast 30 FPS Tracking): Skips YOLO completely. Crops each saved digit
    box, checks the 7 segment zones via OpenCV brightness thresholding, and
    decodes the digit in < 2 ms per frame.
  - Auto-Recovery Failsafe: If invalid 7-segment patterns persist OR the global
    reference patch shifts (e.g., camera bumped), Mode A automatically re-triggers
    on the next frame to re-lock the coordinates.
"""

import time
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = "best_int8.tflite"   # Path to your quantized LiteRT model
VIDEO_SOURCE = 0                  # 0 for webcam/Pi cam, or "meter_video.mp4"
CONF_THRESHOLD = 0.45             # Minimum YOLO confidence for lock-on boxes
IOU_THRESHOLD = 0.45              # NMS overlap threshold
BRIGHTNESS_RATIO_THRESH = 0.40    # Fraction of lit pixels for a segment to be ON
INVALID_FRAME_LIMIT = 5           # Consecutive bad frames before re-lock
SHIFT_MAD_THRESH = 28.0           # Mean pixel diff threshold for camera bump

# Standard 7-segment bitmask lookup: (A, B, C, D, E, F, G)
#     --A--
#    |     |
#    F     B
#    |     |
#     --G--
#    |     |
#    E     C
#    |     |
#     --D--
SEGMENT_MAP = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
    (1, 1, 1, 0, 1, 1, 1): "A",
    (0, 1, 1, 1, 1, 1, 0): "U",
    (0, 0, 0, 0, 0, 0, 1): "-",
}

# Dataset classes from data.yaml
CLASS_NAMES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ".", "A", "V", "U", "-"
]


# ---------------------------------------------------------------------------
# LiteRT YOLO Helper (Mode A: Lock-On)
# ---------------------------------------------------------------------------
class LiteRTYOLOLockOn:
    """Minimal INT8 LiteRT wrapper to run YOLO inference only during lock-on."""

    def __init__(self, model_path: str):
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        self.input_shape = self.input_details["shape"]  # [1, H, W, 3]
        self.img_h = int(self.input_shape[1])
        self.img_w = int(self.input_shape[2])

        self.in_dtype = self.input_details["dtype"]
        self.in_scale, self.in_zero = self.input_details["quantization"]
        self.out_dtype = self.output_details["dtype"]
        self.out_scale, self.out_zero = self.output_details["quantization"]

    def detect_boxes(self, frame_bgr: np.ndarray):
        """Returns a list of digit bounding boxes sorted left-to-right."""
        orig_h, orig_w = frame_bgr.shape[:2]

        # Preprocess: BGR -> RGB, resize to model input size
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_w, self.img_h))
        input_tensor = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0

        # Quantize input if the model expects INT8 / UINT8
        if self.in_dtype in (np.int8, np.uint8) and self.in_scale > 0:
            input_tensor = (input_tensor / self.in_scale + self.in_zero).astype(self.in_dtype)
        else:
            input_tensor = input_tensor.astype(self.in_dtype)

        # Run inference
        self.interpreter.set_tensor(self.input_details["index"], input_tensor)
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.output_details["index"])

        # Dequantize output back to float32
        if self.out_dtype in (np.int8, np.uint8) and self.out_scale > 0:
            output = (raw_out.astype(np.float32) - self.out_zero) * self.out_scale
        else:
            output = raw_out.astype(np.float32)

        output = np.squeeze(output)

        # Handle both [num_features, num_boxes] and [num_boxes, 6] end-to-end formats
        boxes_xywh, scores, class_ids = [], [], []
        if output.ndim == 2 and output.shape[1] == 6:
            # End-to-end NMS-free output (e.g., YOLO26): [x1, y1, x2, y2, conf, cls]
            for det in output:
                x1, y1, x2, y2, conf, cls_id = det
                if conf < CONF_THRESHOLD:
                    continue
                x1 = int(max(0, x1 * orig_w / self.img_w))
                y1 = int(max(0, y1 * orig_h / self.img_h))
                x2 = int(min(orig_w - 1, x2 * orig_w / self.img_w))
                y2 = int(min(orig_h - 1, y2 * orig_h / self.img_h))
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(conf))
                class_ids.append(int(cls_id))
        else:
            # Standard YOLO output: [4 + num_classes, num_anchors]
            if output.shape[0] < output.shape[1]:
                output = output.T
            for row in output:
                cx, cy, w, h = row[:4]
                cls_scores = row[4:]
                cls_id = int(np.argmax(cls_scores))
                conf = float(cls_scores[cls_id])
                if conf < CONF_THRESHOLD:
                    continue
                x1 = int(max(0, (cx - w / 2) * orig_w / self.img_w))
                y1 = int(max(0, (cy - h / 2) * orig_h / self.img_h))
                bw = int(min(orig_w - x1, w * orig_w / self.img_w))
                bh = int(min(orig_h - y1, h * orig_h / self.img_h))
                boxes_xywh.append([x1, y1, bw, bh])
                scores.append(conf)
                class_ids.append(cls_id)

        # Apply Non-Maximum Suppression to remove overlapping duplicates
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, CONF_THRESHOLD, IOU_THRESHOLD)
        locked_slots = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes_xywh[i]
                if w > 4 and h > 4:
                    label = CLASS_NAMES[class_ids[i]] if class_ids[i] < len(CLASS_NAMES) else "?"
                    locked_slots.append((x, y, x + w, y + h, label))

        # Sort left-to-right so digits read in natural order
        locked_slots.sort(key=lambda b: b[0])
        return locked_slots


# ---------------------------------------------------------------------------
# Fast OpenCV 7-Segment Decoder (Mode B: 30 FPS Tracking)
# ---------------------------------------------------------------------------
def decode_7_segment(digit_gray: np.ndarray) -> str:
    """
    Decodes a single grayscale digit crop into a character by checking the
    percentage of lit pixels inside each of the 7 standard segment ROIs.
    Returns '?' if the lit pattern does not match a valid digit/symbol.
    """
    h, w = digit_gray.shape[:2]
    if h < 12 or w < 8:
        return "?"

    # Adaptive/Otsu threshold isolates glowing/dark segments from background
    _, thresh = cv2.threshold(digit_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Approximate relative geometry of the 7 segments inside a digit box:
    # (y1_frac, y2_frac, x1_frac, x2_frac)
    dw = int(w * 0.25)
    dh = int(h * 0.14)
    ch = int(h * 0.10)

    segments = [
        thresh[0:dh, dw:w - dw],                                   # A (top)
        thresh[dh:h // 2 - ch // 2, w - dw:w],                     # B (top-right)
        thresh[h // 2 + ch // 2:h - dh, w - dw:w],                 # C (bottom-right)
        thresh[h - dh:h, dw:w - dw],                               # D (bottom)
        thresh[h // 2 + ch // 2:h - dh, 0:dw],                     # E (bottom-left)
        thresh[dh:h // 2 - ch // 2, 0:dw],                         # F (top-left)
        thresh[h // 2 - ch // 2:h // 2 + ch // 2, dw:w - dw],      # G (middle)
    ]

    state = []
    for seg in segments:
        if seg.size == 0:
            state.append(0)
            continue
        on_ratio = cv2.countNonZero(seg) / float(seg.size)
        state.append(1 if on_ratio >= BRIGHTNESS_RATIO_THRESH else 0)

    return SEGMENT_MAP.get(tuple(state), "?")


def build_display_roi(slots):
    """Creates an outer bounding box encompassing all locked digit slots."""
    x1 = min(s[0] for s in slots)
    y1 = min(s[1] for s in slots)
    x2 = max(s[2] for s in slots)
    y2 = max(s[3] for s in slots)
    return (x1, y1, x2, y2)


# ---------------------------------------------------------------------------
# Main Hybrid Loop
# ---------------------------------------------------------------------------
def main():
    print(f"[INIT] Loading INT8 LiteRT model from {MODEL_PATH}...")
    detector = LiteRTYOLOLockOn(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    mode = "LOCK_ON"
    locked_slots = []
    ref_patch_gray = None
    display_roi = None
    invalid_streak = 0
    lock_on_count = 0

    print("[RUN] Starting hybrid pipeline. Press 'q' to quit, 'r' to force re-lock.")

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        reading_str = ""
        is_valid_frame = True

        # -------------------- MODE A: LOCK-ON (Runs YOLO once) --------------------
        if mode == "LOCK_ON":
            lock_on_count += 1
            locked_slots = detector.detect_boxes(frame)

            if len(locked_slots) > 0:
                display_roi = build_display_roi(locked_slots)
                x1, y1, x2, y2 = display_roi
                ref_patch_gray = gray[y1:y2, x1:x2].copy()
                invalid_streak = 0
                mode = "TRACKING"
                print(f"[LOCK-ON #{lock_on_count}] Locked {len(locked_slots)} slots -> Switching to 30 FPS OpenCV tracking.")
            else:
                reading_str = "SEARCHING..."

        # ---------------- MODE B: FAST TRACKING (30 FPS OpenCV) -------------------
        else:
            # Failsafe 1: Check for physical camera shift via Mean Absolute Difference
            x1, y1, x2, y2 = display_roi
            cur_patch = gray[y1:y2, x1:x2]
            if cur_patch.shape == ref_patch_gray.shape:
                mad = float(np.mean(cv2.absdiff(cur_patch, ref_patch_gray)))
            else:
                mad = 999.0

            if mad > SHIFT_MAD_THRESH:
                print(f"[FAILSAFE] Camera shift detected (MAD={mad:.1f}) -> Re-triggering YOLO Lock-On!")
                mode = "LOCK_ON"
                continue

            # Decode each saved slot using fast OpenCV brightness checks
            decoded_chars = []
            for (sx1, sy1, sx2, sy2, yolo_label) in locked_slots:
                if yolo_label == ".":
                    decoded_chars.append(".")
                    cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (255, 200, 0), 1)
                    continue

                crop = gray[sy1:sy2, sx1:sx2]
                ch = decode_7_segment(crop)
                decoded_chars.append(ch)
                if ch == "?":
                    is_valid_frame = False

                color = (0, 255, 0) if ch != "?" else (0, 0, 255)
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color, 2)
                cv2.putText(frame, ch, (sx1, max(15, sy1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            reading_str = "".join(decoded_chars)

            # Failsafe 2: Re-lock if impossible 7-segment patterns persist
            if not is_valid_frame:
                invalid_streak += 1
                if invalid_streak >= INVALID_FRAME_LIMIT:
                    print(f"[FAILSAFE] {invalid_streak} invalid frames in a row -> Re-triggering YOLO Lock-On!")
                    mode = "LOCK_ON"
                    continue
            else:
                invalid_streak = 0

        # Calculate real-time FPS and draw HUD overlay
        fps = 1.0 / max(1e-6, (time.perf_counter() - t0))
        hud = f"MODE: {mode} | FPS: {fps:.1f} | Reading: {reading_str}"
        cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        cv2.imshow("ARK Smart Meter Edge Pipeline", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            print("[MANUAL] Re-lock requested.")
            mode = "LOCK_ON"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()