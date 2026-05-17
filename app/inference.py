# INCIDENT-AI-SERVICE/app/inference.py

import os
import json
import time
import urllib.request
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F

from app.config import MODEL_PATH, LABEL_MAP_PATH, DEVICE as _CFG_DEVICE

# -------------------------
# DEVICE
# -------------------------
DEVICE = _CFG_DEVICE if _CFG_DEVICE else (
    "cuda" if torch.cuda.is_available() else "cpu"
)

# -------------------------
# MODEL DOWNLOAD URL
# -------------------------
MODEL_URL = (
    "https://huggingface.co/ABENEZERSELESHI/incident_report_model_2.0/resolve/main/incident_classifier.pth"
)

# -------------------------
# CUSTOM CNN MODEL
# -------------------------
class IncidentClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(IncidentClassifier, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = torch.relu(self.bn4(self.conv4(x)))

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        x = torch.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)

        return x

# -------------------------
# DOWNLOAD HELPER
# -------------------------
def download_with_retry(url, path, retries=3):

    for i in range(retries):

        try:
            print(f"⬇️ Attempt {i+1} downloading model...")

            urllib.request.urlretrieve(url, path)

            with open(path, "rb") as f:
                first_bytes = f.read(20)

            if first_bytes.startswith(b"<"):
                raise RuntimeError("Downloaded file is HTML, not model binary.")

            print("✅ Model downloaded successfully")
            return

        except Exception as e:

            print(f"❌ Retry {i+1} failed:", e)

            if os.path.exists(path):
                os.remove(path)

            time.sleep(2)

    raise RuntimeError("Download failed after retries")

# -------------------------
# ENSURE MODEL EXISTS
# -------------------------
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

if os.path.exists(MODEL_PATH):
    print("🗑 Removing old cached model...")
    os.remove(MODEL_PATH)

print("⬇️ Downloading fresh model...")
download_with_retry(MODEL_URL, MODEL_PATH)

# -------------------------
# LOAD LABEL MAP
# -------------------------
with open(LABEL_MAP_PATH, "r") as f:
    ID2LABEL = json.load(f)

# -------------------------
# CREATE MODEL
# -------------------------
model = IncidentClassifier(num_classes=3)

# -------------------------
# LOAD CHECKPOINT
# -------------------------
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

if "model_state_dict" not in checkpoint:
    raise RuntimeError(
        "Checkpoint missing 'model_state_dict'"
    )

model.load_state_dict(checkpoint["model_state_dict"])

# -------------------------
# FINALIZE MODEL
# -------------------------
model.to(DEVICE)
model.eval()

print("✅ Model loaded successfully")

# -------------------------
# TRANSFORMS
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------
# PREDICTION
# -------------------------
def predict(image_path):

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise RuntimeError(f"Failed to open image: {e}")

    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(image)

        probs = F.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, dim=1)

    return {
        "priority": ID2LABEL[str(pred.item())],
        "confidence": round(confidence.item(), 4)
    }

    