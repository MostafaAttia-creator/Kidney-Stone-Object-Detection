from pathlib import Path
from ultralytics import YOLO


def train_model(
    data_yaml: str = "configs/data.yaml",
    model_name: str = "yolo11n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "models",
    name: str = "kidney_stone",
):
    model = YOLO(model_name)
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        patience=15,
        save=True,
    )


if __name__ == "__main__":
    train_model()