"""Train Riya's custom object model (keys, wallet, medicine strip, door, stairs, etc.).
1. Collect 150-300+ photos per class in varied rooms, lighting and angles (phone camera is fine).
2. Label them with Roboflow, CVAT or Label Studio (export in "YOLOv8" format) into dataset/.
3. python train.py      -> best model is copied to models/best.pt, which server.py loads automatically.
Use a GPU (Google Colab is free) - CPU training will be very slow."""
import shutil, os
from ultralytics import YOLO

model = YOLO("yolov8s.pt")                       # start from pretrained COCO weights (transfer learning)
model.train(data="data.yaml", epochs=100, imgsz=640, batch=16, patience=20,
            augment=True, degrees=10, fliplr=0.5, hsv_h=0.02, mosaic=1.0)
metrics = model.val()
print("mAP50:", metrics.box.map50, " mAP50-95:", metrics.box.map)
os.makedirs("models", exist_ok=True)
shutil.copy(model.trainer.best, "models/best.pt")
print("Saved models/best.pt")
