# 🚦 Traffic Sign Detection using YOLOv8  

Bu proje, **YOLOv8** kullanarak **trafik levhalarını gerçek zamanlı olarak kamera ile** algılayan bir yapay zekâ sistemidir aynı kamera karesinde birden fazla tabelayı algılayabilir.  
Model, **10.589 görsel** kullanılarak eğitilmiştir. 

---

## 🧠 Genel Bakış  

Model, **GTSRB (German Traffic Sign Recognition Benchmark)** veri setiyle eğitilmiştir.  
Veri seti boyutu nedeniyle **dataset dosyaları bu repo içinde paylaşılmamıştır**.  
Bu nedenle model **tekrardan eğitilemez**, sadece **hazır eğitilmiş modelle çalıştırılabilir**.  

---

## 📂 Proje Yapısı  

```
📦 traffic-sign-detection
├── runs/
│   └── detect/
│       └── traffic_sign_model3/
│           └── weights/
│               └── best.pt     # Eğitilmiş model dosyası
├── templates/
    └──index.html               # Son 5 tabelayı kayıt edebileceğiniz ve kamerayı görebileceğiniz arayüz
├── train_yolo.py               # Eğitim betiği (dataset gerektirir)
├── realtime3.py                # Gerçek zamanlı tespit
├── app2.py                     #Gerçek zamanlı kamera tespiti ve server
└── README.md
```

---

## 🧩 Gereksinimler  

```bash
pip install ultralytics opencv-python pandas numpy
```

GPU kullanıyorsan CUDA sürümünün **PyTorch ile uyumlu** olduğundan emin ol.  
(Örnek: CUDA 12.1 + PyTorch 2.2)

---

## 🧠 Model Eğitimi (Bilgi Amaçlı)

Bu proje ilk olarak `train_yolo.py` betiğiyle eğitilmiştir.  
Eğitim sırasında veri setindeki her görsel için **YOLO formatında etiket dosyaları (.txt)** oluşturulmuştur.

Eğitim parametreleri:
| Parametre | Değer |
|------------|--------|
| Görsel Sayısı | 10.589 |
| Model | YOLOv8n |
| Epoch | 50 |
| Artırma | augment, mosaic, mixup |

> **Not:** Dataset dosyaları repo’da yer almadığı için `train_yolo.py` çalıştırılamaz.  
> Eğitim sadece bilgilendirme amaçlı paylaşılmıştır.

---

## 🎥 Gerçek Zamanlı Tespit  

Eğitilmiş model (`best.pt`), **kamera akışı** üzerinden canlı trafik levhası tespiti yapar.  
Kod, tespitleri sabitlemek için basit bir **Centroid Tracker** sistemi kullanır.

### Çalıştırmak için:
```bash
python realtime3.py
```

Kamera akışı başladığında:
- Trafik levhaları yeşil kutularla işaretlenir.  
- Her tespit, modelin sınıf etiketi ve güven değeriyle gösterilir.  
- Çıkmak için **Q** tuşuna basın.  

---

## ⚙️ Parametreler  

| Parametre | Açıklama | Varsayılan |
|------------|-----------|-------------|
| `CONF_THRESHOLD` | Minimum güven eşiği | `0.25` | 
| `IOU_THRESHOLD` | Nesne çakışma eşiği | `0.6` |
| `UPSCALE_SIZE` | Model giriş boyutu | `2048` |
| `KEEP_FRAMES` | Takip kaybı toleransı | `6` |
| `ZOOM_FACTOR` | Görüntü zoom oranı | `1.5` |

---

## 💾 Model Dosyası  

Eğitilmiş model dosyası:
```
runs/detect/traffic_sign_model3/weights/best.pt
```

Bu dosya doğrudan `realtime3.py` içinde kullanılır.  
Dataset olmadan inference yapılabilir, ancak yeniden eğitim **mümkün değildir**.


---

## 🏁 Özet  

| Özellik | Değer |
|----------|--------|
| Model | YOLOv8n |
| Görsel Sayısı | 10.589 |
| Tespit Türü | Gerçek zamanlı |
| Kullanım | ✅ Hazır model ile çalışır |

---
## 📸 Proje Görselleri

| Speed Limit 70 | Uneven Road | Birden Fazla Algılama |
|-----------|-----------|-----------|
| ![1](img/1.png) | ![2](img/2.png) | ![3](img/3.png) |

| Model Eğitim | Model Eğitim |
|-----------|-----------|
| ![4](img/4.PNG) | ![5](img/5.PNG) |

| Arayüz |
|-----------|
| ![6](img/6.png) |
## 👨‍💻 Geliştirici  

**Alperen Kaymaz**  
🚗 Bilgisayarlı Görü & Yapay Zekâ  
