"""Riya server: serves the web app and (optionally) runs YOLO for better/custom detection.
Run:  python server.py   then open http://localhost:8000 in Chrome or Edge.
Uses models/best.pt (your custom-trained model) if present, otherwise yolov8n.pt (80 COCO classes).
Nothing is saved to disk; frames are processed in memory and discarded."""
import io, os
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import uvicorn

app = FastAPI(title="SMART AI VISION - RIYA")
_model = None

def model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        path = "models/best.pt" if os.path.exists("models/best.pt") else "yolov8n.pt"
        print("Loading", path)
        _model = YOLO(path)
    return _model

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    res = model().predict(img, conf=0.35, verbose=False)[0]
    out = []
    for b in res.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        out.append({"class": res.names[int(b.cls)], "score": float(b.conf),
                    "bbox": [x1, y1, x2 - x1, y2 - y1]})   # same format as the browser model
    return {"detections": out}

@app.get("/")
def index():
    return FileResponse("static/index.html")

app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
