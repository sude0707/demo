import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# =====================
# AYARLAR
# =====================
IMG_SIZE = 128          # daha hızlı olsun diye 128x128
BATCH_SIZE = 16
LR = 1e-3

# Çok uzun eğitim için büyük tutuyoruz, Ctrl+C ile durduracaksın
EPOCHS = 10_000

# Dataset klasörü (bu dosyanın yanındaki "Garbage classification" klasörü)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Garbage classification")

TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR   = os.path.join(DATA_DIR, "val")

NUM_WORKERS = 0   # Windows için en stabil

# =====================
# DEVICE (CUDA VARSA GPU)
# =====================
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ CUDA bulundu, GPU kullanılacak.")
    print("GPU:", torch.cuda.get_device_name(0))
    torch.backends.cudnn.benchmark = True
else:
    device = torch.device("cpu")
    print("⚠️ CUDA yok, CPU kullanılacak.")

# =====================
# VERİ DÖNÜŞÜMLERİ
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
# DATASET & DATALOADER
# =====================
if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(VAL_DIR):
    raise SystemExit(f"HATA: '{TRAIN_DIR}' veya '{VAL_DIR}' klasörü bulunamadı!")

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
val_dataset   = datasets.ImageFolder(VAL_DIR,   transform=transform)

pin_memory = (device.type == "cuda")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)

num_classes = len(train_dataset.classes)
print("Sınıflar:", train_dataset.classes)
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

# =====================
# MODEL (MobileNetV2)
# =====================
# Yeni torchvision sürümleri için enum'lu kullanım:
try:
    from torchvision.models import MobileNet_V2_Weights
    weights = MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    print("✅ Pretrained weights: MobileNet_V2_Weights.DEFAULT")
except Exception:
    # Eski/uyumsuz sürümde string ile deneriz
    try:
        model = models.mobilenet_v2(weights="DEFAULT")
        print("✅ Pretrained weights: 'DEFAULT'")
    except Exception as e:
        print("⚠️ Pretrained indirilemedi, weights=None:", str(e))
        model = models.mobilenet_v2(weights=None)

# Backbonu dondur (CPU'da çok hız kazandırır; istersen kaldırabilirsin)
for p in model.features.parameters():
    p.requires_grad = False

model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR
)

# CUDA varsa otomatik AMP (daha hızlı, daha az VRAM)
use_amp = (device.type == "cuda")
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

# =====================
# CHECKPOINT FONKSİYONU
# =====================
def save_checkpoint(path, epoch, best_acc):
    ckpt = {
        "epoch": epoch,
        "best_acc": best_acc,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "classes": train_dataset.classes,
        "class_to_idx": train_dataset.class_to_idx,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "lr": LR,
    }
    torch.save(ckpt, path)

# =====================
# TRAIN LOOP (Ctrl+C ile istediğin epoch'ta durdur)
# =====================
best_acc = 0.0
start_time = time.time()

print("\nEğitim başladı. Uzun sürecek, durdurmak için istediğin zaman Ctrl+C yapabilirsin.\n")

try:
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            if pin_memory:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
            else:
                images = images.to(device)
                labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item()

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.inference_mode():
            for images, labels in val_loader:
                if pin_memory:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                else:
                    images = images.to(device)
                    labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        train_loss = running_loss / max(1, len(train_loader))
        v_loss = val_loss / max(1, len(val_loader))
        acc = (correct / total * 100) if total else 0.0
        elapsed_min = (time.time() - start_time) / 60

        print(f"Epoch {epoch} | "
              f"TrainLoss {train_loss:.4f} | "
              f"ValLoss {v_loss:.4f} | "
              f"ValAcc {acc:.2f}% | "
              f"{elapsed_min:.1f} dk")

        # En iyi modeli kaydet
        if acc > best_acc:
            best_acc = acc
            save_checkpoint(os.path.join(BASE_DIR, "garbage_checkpoint_best.pth"),
                            epoch, best_acc)

        # Son durumu her epoch sonunda kaydet
        save_checkpoint(os.path.join(BASE_DIR, "garbage_checkpoint_last.pth"),
                        epoch, best_acc)

except KeyboardInterrupt:
    print("\n🛑 Ctrl+C algılandı. Ara checkpoint kaydediliyor...")
    save_checkpoint(os.path.join(BASE_DIR, "garbage_checkpoint_interrupt.pth"),
                    epoch, best_acc)

finally:
    # Sadece ağırlık isteyen `realtime.py` için sade model kaydı
    torch.save(model.state_dict(),
               os.path.join(BASE_DIR, "garbage_model_last.pth"))
    print("\n✅ Kayıtlar tamam:")
    print(" - garbage_checkpoint_best.pth      (en iyi epoch, tam checkpoint)")
    print(" - garbage_checkpoint_last.pth      (son epoch, tam checkpoint)")
    print(" - garbage_checkpoint_interrupt.pth (Ctrl+C ile çıkınca)")
    print(" - garbage_model_last.pth           (sadece model ağırlığı)")
