# SMART AI VISION – RIYA

Voice-first visual companion for blind and visually impaired users: live object detection, pose/activity hints,
clothing colours, OCR, wake word ("Hey Riya"), spoken answers in 6 languages.

## Run (two ways)

**A. Quickest – no Python needed**
```
cd static
python -m http.server 8000
```
Open http://localhost:8000 in **Google Chrome or Edge** (needed for speech recognition), press **Space** (or Start Assistant),
allow camera + microphone. Needs internet the first time (models and OCR download from a CDN, then cache).

**B. With the Python YOLO server (better + custom objects)**
```
pip install -r requirements.txt
python server.py
```
Open http://localhost:8000, tick **Use custom YOLO server**.

## Talk to Riya
- "Hey Riya, what is in front of me?" / "Riya, what am I wearing?" / "Am I holding my phone?" / "Is anyone near me?"
- "What is written here?" (reads text with OCR) / "Where is my laptop?" / "Is it safe to walk?"
- "Speak slower", "Speak Telugu", "Stop assistant".
- After the wake word, follow-up questions work for 25 seconds without repeating "Riya".

## What it can and cannot detect
The built-in browser model (COCO) knows ~80 classes: person, chair, table, laptop, mobile phone, bottle, cup, book,
remote, bag, backpack, spoon, car, bus, bicycle, dog and more. It does **not** know: keys, wallet, medicine strips,
earphones/AirPods, chargers, pens, doors, stairs, electrical switches, watches, glasses.
To detect those you must **train a custom model** with `train.py` + `data.yaml` (see comments in `train.py`),
then restart `server.py`. Pretrained weights cannot detect them reliably, and I could not train it for you without your photos.

## Known limits
- Activities (sitting, waving, raising hand, holding phone) are rule-based on pose + objects and are spoken as "possibly".
- Walking/running need video motion and are only reported as "possibly moving".
- Clothing: colours are sampled from the torso/leg area; type is generic ("top", "trousers or skirt").
- Spoken object names are translated for ~13 common classes; others fall back to English. Question understanding is
  English keyword-based (anything unrecognised gets a scene description). For full multilingual understanding, add an LLM API behind the server.
- Voice quality in Telugu/Tamil/Kannada/Malayalam depends on voices installed in your OS/browser.
- Camera detection cannot prove a path is safe. Riya never says it is.

## Privacy
Video stays in your browser; nothing is recorded or stored. Speech recognition in Chrome sends audio to Google's service.
OCR and models download from CDNs. The optional server processes frames in memory only.

## Files
`static/index.html` app · `server.py` FastAPI + YOLO · `train.py` + `data.yaml` custom training · `requirements.txt`
