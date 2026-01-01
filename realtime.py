import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# =====================
# AYARLAR
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Önerilen: en iyi checkpoint
# MODEL_PATH = os.path.join(BASE_DIR, "garbage_checkpoint_best.pth")

# İstersen interrupt veya last de kullanabilirsin:
# MODEL_PATH = os.path.join(BASE_DIR, "garbage_checkpoint_interrupt.pth")
# MODEL_PATH = os.path.join(BASE_DIR, "garbage_model_last.pth")

MODEL_PATH = os.path.join(BASE_DIR, "garbage_checkpoint_best.pth")

# Varsayılan sınıf isimleri (checkpoint'ten override edeceğiz)
DEFAULT_CLASS_NAMES = ['glass', 'metal', 'paper', 'plastic', 'trash']

CONF_THRESHOLD = 0.70
IMG_SIZE = 128  # train.py ile aynı olsun

# =====================
# DEVICE (GPU VARSA KULLAN)
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# =====================
# MODEL KURULUMU
# =====================
# Aynı MobileNetV2 mimarisi
model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(model.last_channel, len(DEFAULT_CLASS_NAMES))

if not os.path.exists(MODEL_PATH):
    print(f"⚠️ UYARI: '{MODEL_PATH}' bulunamadı! Lütfen önce train.py çalıştır.")
    raise SystemExit

state = torch.load(MODEL_PATH, map_location=device)

# Checkpoint (dict) mi yoksa direkt state_dict mi?
if isinstance(state, dict) and "model_state" in state:
    # Tam checkpoint (best/last/interrupt)
    model.load_state_dict(state["model_state"])
    class_names = state.get("classes", DEFAULT_CLASS_NAMES)
    print(f"✅ Checkpoint yüklendi: {MODEL_PATH}")
else:
    # Sadece model.state_dict() kaydedilmiş
    model.load_state_dict(state)
    class_names = DEFAULT_CLASS_NAMES
    print(f"✅ Model state_dict yüklendi: {MODEL_PATH}")

model.to(device)
model.eval()

# =====================
# TRANSFORM
# =====================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================
# KAMERA DÖNGÜSÜ
# =====================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera açılamadı!")
    raise SystemExit

print("Kamera başlatıldı. Çıkmak için 'q'ya bas.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # BGR -> RGB -> PIL
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img)

    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, pred = torch.max(probabilities, 1)

        score = confidence.item()
        if score > CONF_THRESHOLD:
            cls_idx = pred.item()
            cls_name = class_names[cls_idx] if cls_idx < len(class_names) else "unknown"
            label = f"{cls_name} ({score * 100:.1f}%)"
            color = (0, 255, 0)   # yeşil
        else:
            label = "Analiz Ediliyor..."
            color = (0, 165, 255) # turuncu

    cv2.putText(
        frame,
        label,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("TUBITAK 2209-A Akilli Atik Ayirma", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Kapatıldı.")
