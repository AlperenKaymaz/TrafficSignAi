import cv2
from ultralytics import YOLO
import numpy as np

# ---------- Model ----------
model_path = "runs/detect/traffic_sign_model3/weights/best.pt"
model = YOLO(model_path)

# ---------- Kamera ----------
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Kamera açılamadı")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
cap.set(cv2.CAP_PROP_FPS, 30)

# ---------- Parametreler ----------
CONF_THRESHOLD = 0.6
IOU_THRESHOLD = 0.6
UPSCALE_SIZE = 2048
KEEP_FRAMES = 6
ZOOM_FACTOR = 1.5  # 1.0 normal, 1.5 zoom

# ---------- Tracker ----------
class CentroidTracker:
    def __init__(self, max_lost=6):
        self.next_id = 0
        self.objects = {}
        self.lost = {}
        self.max_lost = max_lost

    def update(self, detections):
        new_objects = {}
        for (x1, y1, x2, y2, cls, conf) in detections:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            matched_id = None
            for obj_id, (ox, oy, _) in self.objects.items():
                if abs(cx - ox) < 50 and abs(cy - oy) < 50:
                    matched_id = obj_id
                    break
            if matched_id is None:
                matched_id = self.next_id
                self.next_id += 1
            new_objects[matched_id] = (cx, cy, (x1, y1, x2, y2, cls, conf))
        self.objects = new_objects
        return [v[2] for v in new_objects.values()]

tracker = CentroidTracker(max_lost=KEEP_FRAMES)

last_detections = []
last_seen_frame = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame alınamadı")
        break

    # ---------- Zoom ----------
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2
    zoom_w, zoom_h = int(w / ZOOM_FACTOR), int(h / ZOOM_FACTOR)
    x1, y1 = center_x - zoom_w // 2, center_y - zoom_h // 2
    x2, y2 = x1 + zoom_w, y1 + zoom_h
    frame_zoomed = frame[y1:y2, x1:x2]
    frame_resized = cv2.resize(frame_zoomed, (w, h), interpolation=cv2.INTER_LINEAR)

    # ---------- YOLO Tahmini ----------
    scale = UPSCALE_SIZE / max(w, h)
    if scale > 1:
        new_w, new_h = int(w * scale), int(h * scale)
        frame_infer = cv2.resize(frame_resized, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        frame_infer = frame_resized

    results = model(frame_infer, imgsz=UPSCALE_SIZE, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, max_det=1000, verbose=False)

    detections = []
    for box in results[0].boxes:
        conf = float(box.conf)
        cls = int(box.cls)
        xyxy = box.xyxy[0].cpu().numpy()
        if scale > 1:
            xyxy = xyxy / scale
        x1, y1, x2, y2 = xyxy.astype(int)
        detections.append((x1, y1, x2, y2, cls, conf))

    # Tracker ile güncelle
    detections = tracker.update(detections)

    # Çizim
    for (x1, y1, x2, y2, cls, conf) in detections:
        cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{model.names[cls]} {conf:.2f}"
        cv2.putText(frame_resized, label, (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Traffic Sign Detection with Zoom & Tracker", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
