# Multi-Modal AI Pipeline with PyTorch Vision Components

A portfolio-level multi-modal AI pipeline that combines a PyTorch image
classifier, deterministic text-side reasoning, and a FastAPI serving layer.
The pipeline accepts an image (and optional text context), classifies the
asset, extracts a feature embedding, and returns structured metadata suited
for downstream content tagging, search, and media operations workflows.

> This is a portfolio project. It is **not** a production sports computer
> vision system. The sports/entertainment framing is illustrative: the same
> code applies to any content-tagging workflow.

## What this project demonstrates

- PyTorch image classification with a small custom CNN
- Penultimate-layer feature extraction (embedding vectors)
- FastAPI model serving with multi-part image upload
- Combined image + text workflow routing
- Deterministic rule-based reasoning over model output
- Evaluation with accuracy, precision, recall, and F1
- Dockerized local deployment
- Clean, testable, modular project structure

## Target classes

The first version classifies images into four content-operations classes:

| Class    | Sports/content examples                                  |
|----------|----------------------------------------------------------|
| `event`  | Game moments, press conferences, celebrations            |
| `person` | Athletes, coaches, staff, fans                           |
| `logo`   | Sponsor logos, team marks, broadcast graphics            |
| `product`| Merchandise, equipment, promotional items                |

## Tech stack

Python 3.10+, PyTorch, Torchvision, FastAPI, Uvicorn, Pydantic, Pillow,
NumPy, scikit-learn, Pytest, Docker.

## Quick start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

The API is reachable at `http://localhost:8000`. Interactive Swagger docs at
`http://localhost:8000/docs`.

If no trained model exists, the API automatically runs in **fallback mode**:
predictions are derived from filename keywords so the service is still
runnable end-to-end. Responses include `"model_status": "fallback_no_trained_model"`.

### Train a model

Add images under `data/sample/<class_name>/` and run:

```bash
python src/train.py --data_dir data/sample --epochs 5 --batch_size 16
```

The best checkpoint is written to `models/best_model.pt` and class names to
`models/class_names.json`.

### Evaluate

```bash
python src/evaluate.py --data_dir data/sample --model_path models/best_model.pt
```

### Predict from CLI

```bash
python src/predict.py --image_path data/examples/sample.jpg --model_path models/best_model.pt
```

### Run tests

```bash
pytest
```

### Docker

```bash
docker build -t multimodal-vision-ai-pipeline .
docker run -p 8000:8000 multimodal-vision-ai-pipeline
```

## API surface

| Method | Path                  | Purpose                                            |
|--------|-----------------------|----------------------------------------------------|
| GET    | `/`                   | Service banner                                     |
| GET    | `/health`             | Liveness probe                                     |
| POST   | `/predict/image`      | Image-only classification + metadata               |
| POST   | `/predict/multimodal` | Image + optional text context                      |
| GET    | `/model/info`         | Model path, classes, load status, fallback flag    |

See [`docs/api_examples.md`](docs/api_examples.md) for `curl` examples and
[`docs/architecture.md`](docs/architecture.md) for the flow diagram.

## Repository layout

```text
multimodal-vision-ai-pipeline/
├── app/             # FastAPI service, schemas, inference, reasoning
├── src/             # PyTorch model, training, evaluation, prediction, features
├── data/            # Sample dataset folders (bring your own images)
├── models/          # Trained checkpoints + metrics (gitignored)
├── tests/           # API, reasoning, and model-shape tests
└── docs/            # Architecture, API examples, interview framing
```

## Interview framing

See [`docs/interview_notes.md`](docs/interview_notes.md) for honest, recruiter-
ready framing of what this project does and does not claim.
