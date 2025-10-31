import os
import pandas as pd
from ultralytics import YOLO

# ---------- Ayarlar ----------
dataset_dir = "model/dataset"
images_train_dir = os.path.join(dataset_dir, "images", "train")
labels_train_dir = os.path.join(dataset_dir, "labels", "train")
train_csv_path = "archive (4)/Train.csv"  # GTSRB CSV dosya yolu

# ---------- Train label txt dosyalarını oluştur ----------
df = pd.read_csv(train_csv_path)

# CSV'de sütun adı 'Path', class bilgisi 'ClassId'
class_file_map = {}
for idx, row in df.iterrows():
    filename = os.path.basename(row['Path'])
    class_id = int(row['ClassId'])
    if class_id not in class_file_map:
        class_file_map[class_id] = set()
    class_file_map[class_id].add(filename)

for class_folder in os.listdir(images_train_dir):
    class_folder_path = os.path.join(images_train_dir, class_folder)
    if not os.path.isdir(class_folder_path):
        continue

    label_class_dir = os.path.join(labels_train_dir, class_folder)
    if not os.path.exists(label_class_dir):
        os.makedirs(label_class_dir)

    for img_file in os.listdir(class_folder_path):
        if not img_file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        # CSV’den ClassId bul
        found = False
        for class_id, files in class_file_map.items():
            if img_file in files:
                found = True
                break
        if not found:
            class_id = 0  # CSV’de yoksa 0 al

        txt_path = os.path.join(label_class_dir, os.path.splitext(img_file)[0] + ".txt")
        with open(txt_path, "w") as f:
            # YOLO format: class x_center y_center width height (0-1 arası)
            f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")

# ---------- Eğitim ----------
if __name__ == "__main__":
    model = YOLO("yolov8n.pt")  # Önceden eğitilmiş model

    model.train(
        data=os.path.join("dataset.yaml"),  # dataset.yaml path
        epochs=50,
        imgsz=416,        # GPU bellek yetersizse küçültebilirsin
        batch=8,          # GPU bellek yetersizse küçült
        name="traffic_sign_model",
        device=0,          # GPU 0 kullanımı
        augment=True,
        mosaic=True,
        mixup=True
    )
