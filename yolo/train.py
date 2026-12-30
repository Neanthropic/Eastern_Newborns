from ultralytics import YOLO
from pathlib import Path
import os

if __name__ == "__main__":
    YOLO_DIR = Path(__file__).resolve().parent
    os.chdir(YOLO_DIR)

    model = YOLO("yolo26s.pt")
    model.train(
        cfg=YOLO_DIR / "config" / "first_train" / "train_custom.yaml",
        data=YOLO_DIR / "config" / "first_train" / "data.yaml",
    )
