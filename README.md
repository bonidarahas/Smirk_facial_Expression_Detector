# Smirk 2.0 — Facial Expression Detection System

Real-time facial expression detection using a custom CNN, OpenCV face detection, and a FastAPI inference server.

**Detects 7 emotions:** angry · disgust · fear · happy · neutral · sad · surprise

---

## Architecture

```
Smirk_2.0/
├── app/
│   ├── main.py                  # FastAPI application entry point
│   ├── api/
│   │   ├── routes.py            # /predict/image, /predict/batch, /health
│   │   └── schemas.py           # Pydantic request/response models
│   ├── core/
│   │   ├── config.py            # Settings (env-configurable)
│   │   └── model.py             # Lazy model loader + inference helpers
│   └── preprocessing/
│       └── pipeline.py          # Face detection (OpenCV) + crop/normalize
├── model/
│   ├── architecture.py          # SmirkCNN definition (Keras)
│   ├── train.py                 # Training on FER-2013
│   └── evaluate.py              # Confusion matrix + classification report
├── scripts/
│   ├── live_detection.py        # Real-time webcam detection
│   └── batch_inference.py       # Offline batch processing to CSV/JSON
├── tests/                       # pytest unit tests
├── Dockerfile
└── docker-compose.yml
```

---

## Quick Start

### 1. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 2. Set up Kaggle credentials (one-time)

1. Go to https://www.kaggle.com/settings → **Create New Token** → downloads `kaggle.json`
2. Place it at `C:\Users\<you>\.kaggle\kaggle.json`

### 3. Download & extract FER-2013

```powershell
# Download (kaggle CLI installed with pip)
python -m kaggle datasets download -d msambare/fer2013

# Extract (Windows PowerShell)
Expand-Archive -Path fer2013.zip -DestinationPath data
```

### 4. Train the model

```powershell
python model/train.py --data_dir data --epochs 60
```

Trained weights are saved to `model/weights/smirk_cnn.keras`.

### 5. Run the API server

```powershell
python -m uvicorn app.main:app --reload
```

Interactive docs at **http://localhost:8000/docs**

### 6. Live webcam detection

```powershell
python scripts/live_detection.py
python scripts/live_detection.py --show_probs   # with probability bars
```

### 7. Batch offline inference

```powershell
python scripts/batch_inference.py --input_dir samples/ --output results.json --annotate
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/api/v1/health` | Health check + model status |
| `POST` | `/api/v1/predict/image` | Single image → JSON predictions |
| `POST` | `/api/v1/predict/image/annotated` | Single image → annotated JPEG |
| `POST` | `/api/v1/predict/batch` | Up to 100 images → JSON predictions |

### Example — predict a single image

```bash
curl -X POST http://localhost:8000/api/v1/predict/image \
  -F "file=@photo.jpg"
```

```json
{
  "num_faces": 1,
  "predictions": [{
    "face_index": 0,
    "bbox": [120, 45, 180, 180],
    "emotion": "happy",
    "confidence": 0.9312,
    "probabilities": {
      "angry": 0.002, "disgust": 0.001, "fear": 0.003,
      "happy": 0.9312, "neutral": 0.041, "sad": 0.008, "surprise": 0.014
    }
  }],
  "message": ""
}
```

---

## Docker

```bash
docker-compose up --build
```

---

## Configuration

All settings can be overridden via environment variables or a `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `model/weights/smirk_cnn.keras` | Path to trained weights |
| `IMG_SIZE` | `48` | Input image size |
| `BATCH_SIZE` | `32` | Inference batch size |
| `MAX_BATCH_IMAGES` | `100` | Max images per batch request |
| `CONFIDENCE_THRESHOLD` | `0.4` | Minimum confidence to include a prediction |

---

## Tests

```bash
pytest tests/ -v
```
