import os
from pathlib import Path
from shutil import copy2

import torch

BASE_DIR = Path(__file__).resolve().parent


def main():
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / "runs" / "settings"))
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    batch = 8 if device == 0 else 4
    img_size = 640

    settings = dict(
        data=str(BASE_DIR / "dataset" / "data.yaml"),
        imgsz=img_size,
        batch=batch,
        device=device,
        workers=0,
        plots=False,
        project=str(BASE_DIR / "runs"),
    )

    model = YOLO(BASE_DIR / "weights" / "yolo26n.pt")
    model.train(
        **settings,
        epochs=50,
        seed=42,
        degrees=12.0,
        perspective=0.0005,
        scale=0.6,
        mosaic=0.5,
        hsv_s=0.5,
        hsv_v=0.4,
        name="classroom_sign",
    )

    best_pt = Path(model.trainer.best)
    best_model = YOLO(best_pt)
    metrics = best_model.val(**settings, split="test", name="classroom_sign_test")
    print(f"mAP50 на test: {metrics.box.map50:.3f}")

    copy2(best_pt, BASE_DIR / "weights" / "best.pt")
    onnx_file = Path(best_model.export(format="onnx", imgsz=img_size, simplify=False))
    copy2(onnx_file, BASE_DIR / "weights" / "best.onnx")


if __name__ == "__main__":
    main()
