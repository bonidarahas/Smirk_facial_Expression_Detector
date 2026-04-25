from pydantic import BaseModel, Field


class EmotionProbabilities(BaseModel):
    angry: float
    disgust: float
    fear: float
    happy: float
    neutral: float
    sad: float
    surprise: float


class FacePrediction(BaseModel):
    face_index: int
    bbox: tuple[int, int, int, int] = Field(description="(x, y, w, h)")
    emotion: str
    confidence: float
    probabilities: EmotionProbabilities


class ImagePredictionResponse(BaseModel):
    num_faces: int
    predictions: list[FacePrediction]
    message: str = ""


class BatchImageResult(BaseModel):
    image_index: int
    filename: str
    num_faces: int
    predictions: list[FacePrediction]


class BatchPredictionResponse(BaseModel):
    total_images: int
    total_faces: int
    results: list[BatchImageResult]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "2.0.0"
