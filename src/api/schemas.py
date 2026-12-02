from pydantic import BaseModel


class Detection(BaseModel):
    label: str
    confidence: float
    bbox: list[float]


class PredictionResponse(BaseModel):
    count: int
    detections: list[Detection]
    annotated_image: str