"""Food-101 classifier service (FA23-BCS-038).

GET  /accuracy -> contents of metrics.json (written by the Kaggle training run, packaged in the image)
POST /predict  -> multipart field "image"  ->  {"label": "apple_pie", "confidence": 0.93}
"""
import io, json, os
from pathlib import Path

import torch
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

BASE = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent))
IMG = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) * 255
KEYS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

torch.set_num_threads(max(1, os.cpu_count() or 1))

metrics = json.loads((BASE / "metrics.json").read_text())
ckpt = torch.load(BASE / "model.pt", map_location="cpu", weights_only=True)
CLASSES = ckpt["classes"]
model = torchvision.models.resnet50(weights=None, num_classes=len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()
del ckpt

app = FastAPI(title="Food-101 classifier")


def preprocess(im):
    """Same pipeline as kaggle/train.py: short side -> 224 (PIL bilinear), centre crop 224, ImageNet norm."""
    im = im.convert("RGB")
    w, h = im.size
    s = IMG / min(w, h)
    nw, nh = max(IMG, round(w * s)), max(IMG, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR, reducing_gap=2.0)
    l, t = (nw - IMG) // 2, (nh - IMG) // 2
    im = im.crop((l, t, l + IMG, t + IMG))
    x = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).view(IMG, IMG, 3)
    x = x.permute(2, 0, 1).float()
    return ((x - MEAN) / STD).unsqueeze(0)


@app.get("/")
def root():
    return {"service": "food101", "endpoints": ["/accuracy", "/predict"]}


@app.get("/accuracy")
def accuracy():
    return {k: metrics[k] for k in KEYS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        im = Image.open(io.BytesIO(await image.read()))
        x = preprocess(im)
    except Exception:
        raise HTTPException(status_code=400, detail="could not read the uploaded image")
    with torch.inference_mode():
        p = torch.softmax(model(x)[0], dim=0)
    conf, idx = p.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
