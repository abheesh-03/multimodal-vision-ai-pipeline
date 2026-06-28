# Multi-Modal AI Pipeline with PyTorch Vision Components

A portfolio-level multi-modal AI pipeline that combines a PyTorch image
classifier, deterministic text-side reasoning, and a FastAPI serving layer.

The pipeline accepts an image and optional text context, classifies the visual
asset, extracts a feature embedding, and returns structured metadata for
downstream content tagging, search, and media operations workflows.

> This is a portfolio project. It is **not** a production sports computer
> vision system. The sports and entertainment framing is illustrative: the same
> architecture can support many content-tagging and media asset workflows.

---

## What this project demonstrates

* PyTorch image classification with a small custom CNN
* Penultimate-layer feature extraction for embedding vectors
* FastAPI model serving with multipart image upload
* Combined image + optional text workflow routing
* Deterministic rule-based reasoning over model output
* Training and evaluation scripts for accuracy, precision, recall, and F1
* Dockerized local deployment
* Clean, testable, modular project structure
* Safe fallback inference when no trained checkpoint is available

---

## Target classes

The first version classifies images into four content-operations classes:

| Class     | Sports/content examples                       |
| --------- | --------------------------------------------- |
| `event`   | Game moments, press conferences, celebrations |
| `person`  | Athletes, coaches, staff, fans                |
| `logo`    | Sponsor logos, team marks, broadcast graphics |
| `product` | Merchandise, equipment, promotional items     |

---

## Tech stack

Python 3.10+, PyTorch, Torchvision, FastAPI, Uvicorn, Pydantic, Pillow,
NumPy, scikit-learn, Pytest, Docker.

---

## Model status

This repository includes the full model code, training scripts, evaluation
scripts, inference layer, API service, tests, and documentation.

A trained checkpoint is **not committed** to the repository by default.

If no trained model exists at `models/best_model.pt`, the API automatically
runs in **fallback mode**. In fallback mode, predictions are derived from
filename keywords so the service remains runnable end-to-end.

Fallback responses include:

```json
{
  "model_status": "fallback_no_trained_model"
}
```

This makes the project easy to demo locally while keeping the model training
path explicit and honest.

---

## Quick start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

The API is reachable at:

```text
http://localhost:8000
```

Interactive Swagger docs are available at:

```text
http://localhost:8000/docs
```

---

## Train a model

Add images under `data/sample/<class_name>/` using this structure:

```text
data/sample/
├── event/
├── person/
├── logo/
└── product/
```

Then run:

```bash
python src/train.py --data_dir data/sample --epochs 5 --batch_size 16
```

The best checkpoint is written to:

```text
models/best_model.pt
```

Class names are written to:

```text
models/class_names.json
```

---

## Evaluate

```bash
python src/evaluate.py --data_dir data/sample --model_path models/best_model.pt
```

The evaluation script reports:

* accuracy
* precision
* recall
* F1 score

Metrics depend on the dataset added by the user.

---

## Predict from CLI

```bash
python src/predict.py --image_path data/examples/sample.jpg --model_path models/best_model.pt
```

---

## Run tests

```bash
pytest
```

---

## Docker

```bash
docker build -t multimodal-vision-ai-pipeline .
docker run -p 8000:8000 multimodal-vision-ai-pipeline
```

---

## API surface

| Method | Path                  | Purpose                                         |
| ------ | --------------------- | ----------------------------------------------- |
| GET    | `/`                   | Service banner                                  |
| GET    | `/health`             | Liveness probe                                  |
| POST   | `/predict/image`      | Image-only classification and metadata          |
| POST   | `/predict/multimodal` | Image + optional text context                   |
| GET    | `/model/info`         | Model path, classes, load status, fallback flag |

See [`docs/api_examples.md`](docs/api_examples.md) for `curl` examples and
[`docs/architecture.md`](docs/architecture.md) for the architecture flow.

---

## Repository layout

```text
multimodal-vision-ai-pipeline/
├── app/             # FastAPI service, schemas, inference, reasoning
├── src/             # PyTorch model, training, evaluation, prediction, features
├── data/            # Sample dataset folders; bring your own images
├── models/          # Trained checkpoints and metrics; gitignored
├── tests/           # API, reasoning, and model-shape tests
└── docs/            # Architecture, API examples, interview framing
```

---

## Architecture summary

```text
Image + Optional Text
        |
        v
FastAPI Upload Endpoint
        |
        v
Image Preprocessing
        |
        v
PyTorch CNN Classifier
        |
        v
Class Prediction + Feature Embedding
        |
        v
Rule-Based Reasoning Layer
        |
        v
Tags + Summary + Workflow Recommendation
        |
        v
JSON API Response
```

---

## Example use case

A content operations team receives visual assets from events, campaigns, or
media workflows.

The system can classify the asset, attach structured metadata, and recommend a
review workflow.

Example output:

```json
{
  "image_class": "event",
  "confidence": 0.91,
  "visual_tags": ["event", "sports", "media"],
  "content_summary": "This appears to be an event-related visual asset.",
  "recommended_workflow": "content_tagging_review",
  "model_status": "model_loaded"
}
```

If no trained model exists, the same API still runs in fallback mode and marks
the response clearly.

---

## Interview framing

This is a portfolio-level project built to demonstrate computer vision pipeline
fundamentals, model serving, and content-tagging workflow design.

A safe way to describe it:

> I built a portfolio-level PyTorch vision pipeline with FastAPI serving,
> model training scripts, evaluation utilities, fallback inference, tests,
> Docker support, and architecture docs. It is designed around content tagging
> workflows and can be trained once labeled image data is added.

What this project does **not** claim:

* It is not a production sports computer vision system.
* It does not claim production highlight detection.
* It does not include a committed trained model checkpoint.
* It does not claim benchmark accuracy without user-provided training data.

See [`docs/interview_notes.md`](docs/interview_notes.md) for more detailed
interview framing.

---

## Future improvements

* Add a labeled image dataset and commit evaluation results
* Replace the custom CNN with ResNet or EfficientNet fine-tuning
* Add CLIP embeddings for stronger multimodal search
* Store embeddings in pgvector
* Add object detection for richer sports/content workflows
* Add video frame sampling for clip-level metadata
* Add a lightweight content review dashboard
* Deploy the API to AWS, Render, or Railway
