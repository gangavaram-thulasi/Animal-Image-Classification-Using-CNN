from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from typing import List

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io
import json
import base64

# -------------------------------------------------
# 1. FastAPI + templates
# -------------------------------------------------
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# 2.Applying CNN Layer:

class AnimalCNN(nn.Module):
    def __init__(self, num_of_classes):
        super(AnimalCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),  
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  
            nn.ReLU(), 
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),  
            nn.MaxPool2d(2, 2),

            #  Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1)),  # 
            nn.Flatten(),                 
            # Final Classification Layer 
            nn.Linear(128, num_of_classes) # 1*1*128 
        )

    def forward(self, x):
        return self.cnn(x)

# -------------------------------------------------
# 3. Load class labels
# -------------------------------------------------
with open("class_labels.json", "r") as f:
    idx_to_class = json.load(f)

idx_to_class = {int(k): v for k, v in idx_to_class.items()}
num_of_classes = len(idx_to_class)

# -------------------------------------------------
# 4. Load model (your 70% model)
# -------------------------------------------------
device = torch.device("cpu")

model = AnimalCNN(num_of_classes=num_of_classes)
state_dict = torch.load("animal_cnn_model_70acc.pth", map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

#  5.preprocessing steps:
 
transform = transforms.Compose([
    transforms.Resize((128,128)),
 
    # Why we do ToTensor is to convert pixel values too [0,1] range.
    transforms.ToTensor(),
 
    # We are normlaizing values to [-1,1] range
    transforms.Normalize((0.5,),(0.5,))
])

# -------------------------------------------------
# 6. Predict Function (ONLY same processing)
# -------------------------------------------------
def predict_image(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # APPLY TRAINING TRANSFORM — nothing extra
    img_t = transform(image).unsqueeze(0)
    img_t = img_t.to(device)

    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    class_name = idx_to_class[pred_idx.item()]
    confidence = conf.item()
    return class_name, confidence

# -------------------------------------------------
# 7. Routes
# -------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "results": None}
    )

# @app.post("/predict", response_class=HTMLResponse)
# async def predict(request: Request, files: List[UploadFile] = File(...)):
#     results = []
#     for file in files:
#         image_bytes = await file.read()
#         class_name, confidence = predict_image(image_bytes)
#         results.append({
#             "filename": file.filename,
#             "class_name": class_name,
#             "confidence": round(confidence * 100, 2),
#         })

#     return templates.TemplateResponse(
#         "index.html",
#         {"request": request, "results": results}
#     )




@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, files: List[UploadFile] = File(...)):
    results = []

    for file in files:
        image_bytes = await file.read()
        class_name, confidence = predict_image(image_bytes)

        # Convert preview to Base64
        encoded_img = base64.b64encode(image_bytes).decode("utf-8")

        results.append({
            "filename": file.filename,
            "class_name": class_name,
            "confidence": round(confidence * 100, 2),
            "image_data": encoded_img
        })

    return templates.TemplateResponse(
        "index.html",
        {"request": request, "results": results}
    )