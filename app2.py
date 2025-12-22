from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import numpy as np
import threading
import time
import base64
from collections import deque

app = Flask(__name__)

# ---------- AYARLAR (Senin Kodunla Birebir) ----------
model_path = "runs/detect/traffic_sign_model3/weights/best.pt"
model = YOLO(model_path)

CONF_THRESHOLD = 0.90
IOU_THRESHOLD = 0.6
UPSCALE_SIZE = 2048
KEEP_FRAMES = 6
ZOOM_FACTOR = 1.5

# ---------- GLOBAL DEĞİŞKENLER ----------
koutput_frame = None
last_detected_sign = "Tespit Yok"
recent_signs = deque(maxlen=5)
last_added_cls = -1
lock = threading.Lock()

# ---------- TRACKER (Senin Kodun) ----------
class CentroidTracker:
    def __init__(self, max_lost=6):
        self.next_id = 0
        self.objects = {}
    def update(self, detections):
        new_objects = {}
        for (x1, y1, x2, y2, cls, conf) in detections:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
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

# ---------- ARKA PLAN İŞLEME DÖNGÜSÜ ----------
def process_camera():
    global output_frame, last_detected_sign, last_added_cls
    
    cap = cv2.VideoCapture(1) # Kamera indeksi
    # 4K Ayarları
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    
    while True:
        ret, frame = cap.read()
        if not ret: continue

        # 1. ZOOM İŞLEMİ
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        zoom_w, zoom_h = int(w / ZOOM_FACTOR), int(h / ZOOM_FACTOR)
        zx1, zy1 = center_x - zoom_w // 2, center_y - zoom_h // 2
        zx2, zy2 = zx1 + zoom_w, zy1 + zoom_h
        frame_zoomed = frame[zy1:zy2, zx1:zx2]
        frame_resized = cv2.resize(frame_zoomed, (w, h), interpolation=cv2.INTER_LINEAR)

        # 2. YOLO TAHMİNİ (Yüksek Çözünürlüklü Upscale)
        scale = UPSCALE_SIZE / max(w, h)
        if scale > 1:
            new_w, new_h = int(w * scale), int(h * scale)
            frame_infer = cv2.resize(frame_resized, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            frame_infer = frame_resized

        # Tahmin (imgsz=UPSCALE_SIZE burada çok kritik!)
        results = model(frame_infer, imgsz=UPSCALE_SIZE, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)

        detections = []
        for box in results[0].boxes:
            conf = float(box.conf)
            cls = int(box.cls)
            xyxy = box.xyxy[0].cpu().numpy()
            if scale > 1:
                xyxy = xyxy / scale
            x1, y1, x2, y2 = xyxy.astype(int)
            detections.append((x1, y1, x2, y2, cls, conf))

        # 3. TRACKER GÜNCELLEME
        tracked_dets = tracker.update(detections)

        # 4. ÇİZİM VE VERİ KAYDI
        with lock:
            if not tracked_dets:
                last_detected_sign = "Tespit Yok"

            for (x1, y1, x2, y2, cls, conf) in tracked_dets:
                class_name = model.names[cls]
                last_detected_sign = f"{class_name} (%{conf*100:.0f})"

                # Resim Geçmişine Ekleme
                if cls != last_added_cls:
                    crop = frame_resized[max(0,y1):y2, max(0,x1):x2]
                    if crop.size > 0:
                        _, buffer = cv2.imencode('.jpg', crop)
                        img_b64 = base64.b64encode(buffer).decode('utf-8')
                        recent_signs.appendleft({"name": class_name, "img": img_b64})
                        last_added_cls = cls

                # Frame üzerine çiz
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_resized, f"{class_name} {conf:.2f}", (x1, max(20, y1-6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Web yayını için kareyi güncelle
            output_frame = frame_resized.copy()

# Thread başlat
threading.Thread(target=process_camera, daemon=True).start()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def stream():
        while True:
            with lock:
                if output_frame is None: continue
                ret, buffer = cv2.imencode('.jpg', output_frame)
                f = buffer.tobytes()
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + f + b'\r\n')
            time.sleep(0.04)
    return Response(stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_data')
def get_data():
    with lock:
        return jsonify(sign=last_detected_sign, history=list(recent_signs))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)