import base64
from io import BytesIO
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "weights" / "best.onnx"

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
img_size = int(session.get_inputs()[0].shape[2])

app = FastAPI(title="Детектирование табличек аудиторий")


def prepare_image(image):
    width, height = image.size
    scale = min(img_size / width, img_size / height)
    new_w = int(round(width * scale))
    new_h = int(round(height * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (img_size, img_size), (114, 114, 114))
    pad_x = (img_size - new_w) // 2
    pad_y = (img_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(pixels, (2, 0, 1))[None, ...]
    return tensor, scale, pad_x, pad_y


def remove_overlaps(boxes, scores, iou_limit=0.45):
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        best = int(order[0])
        keep.append(best)
        if order.size == 1:
            break
        rest = order[1:]
        inter_x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        inter_y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        inter_x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        inter_y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
        area_best = (boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter_area / (area_best + area_rest - inter_area + 1e-6)
        order = rest[iou <= iou_limit]
    return keep


def detect_signs(image, min_conf):
    tensor, scale, pad_x, pad_y = prepare_image(image)
    preds = session.run(None, {input_name: tensor})[0][0].T

    scores = preds[:, 4:].max(axis=1)
    good = scores >= min_conf
    if not np.any(good):
        return []

    preds = preds[good]
    scores = scores[good]

    cx, cy, box_w, box_h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = (cx - box_w / 2.0 - pad_x) / scale
    y1 = (cy - box_h / 2.0 - pad_y) / scale
    x2 = (cx + box_w / 2.0 - pad_x) / scale
    y2 = (cy + box_h / 2.0 - pad_y) / scale
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    width, height = image.size
    results = []
    for idx in remove_overlaps(boxes, scores):
        left = max(0, min(width, int(round(float(boxes[idx, 0])))))
        top = max(0, min(height, int(round(float(boxes[idx, 1])))))
        right = max(0, min(width, int(round(float(boxes[idx, 2])))))
        bottom = max(0, min(height, int(round(float(boxes[idx, 3])))))
        if right <= left or bottom <= top:
            continue
        results.append({
            "confidence": round(float(scores[idx]), 3),
            "box": [left, top, right, bottom],
        })
    return results


def draw_boxes(image, items):
    result_img = image.copy()
    draw = ImageDraw.Draw(result_img)
    line_width = max(3, min(result_img.size) // 160)
    color = (16, 163, 74)

    for item in items:
        left, top, right, bottom = item["box"]
        draw.rectangle([left, top, right, bottom], outline=color, width=line_width)
        text = f"classroom_sign {item['confidence']:.0%}"
        draw.rectangle([left, max(0, top - 20), left + 140, top], fill=color)
        draw.text((left + 5, max(0, top - 16)), text, fill=(255, 255, 255))
    return result_img


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "templates" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Query(0.35, ge=0.05, le=0.95),
):
    raw_bytes = await file.read()
    try:
        with Image.open(BytesIO(raw_bytes), formats=("JPEG", "PNG", "WEBP")) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Не удалось открыть фото. Загрузите JPG, PNG или WEBP.") from None

    items = detect_signs(image, confidence)
    annotated = draw_boxes(image, items)
    buf = BytesIO()
    annotated.save(buf, format="JPEG", quality=88)

    return {
        "count": len(items),
        "confidences": [item["confidence"] for item in items],
        "boxes": [item["box"] for item in items],
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Откройте в браузере: http://127.0.0.1:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
