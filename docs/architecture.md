# Architecture

The pipeline is intentionally small. The point is to show a complete,
end-to-end flow from raw upload to structured response — not to over-engineer
a single component.

## Flow

```text
Image + Optional Text
        |
        v
FastAPI Upload Endpoint  (app/main.py)
        |
        v
Image Preprocessing      (src/dataset.py :: preprocess_pil)
        |
        v
PyTorch CNN Classifier   (src/model.py :: VisionClassifier)
        |
        v
Class Prediction + Feature Embedding   (app/inference.py)
        |
        v
Rule-Based Reasoning Layer             (app/reasoning.py)
        |
        v
Tags + Summary + Workflow Recommendation
        |
        v
JSON API Response  (app/schemas.py)
```

## Responsibilities

| Layer                  | Module               | Responsibility                                                          |
|------------------------|----------------------|--------------------------------------------------------------------------|
| Serving                | `app/main.py`        | HTTP routes, request validation, response shaping                       |
| Inference orchestrator | `app/inference.py`   | Load model once, run preprocessing + forward pass, expose fallback mode |
| Vision model           | `src/model.py`       | Custom CNN with penultimate-layer embedding hook                        |
| Preprocessing          | `src/dataset.py`     | Eval/train transforms, ImageFolder loaders, safe error reporting        |
| Reasoning              | `app/reasoning.py`   | Deterministic class -> tags / summary / workflow rules                  |
| Schemas                | `app/schemas.py`     | Pydantic request/response contracts                                     |
| Training               | `src/train.py`       | CLI training loop, best-checkpoint saving                               |
| Evaluation             | `src/evaluate.py`    | Accuracy / precision / recall / F1, metrics.json                        |
| Feature extraction     | `src/features.py`    | Embedding extraction + cosine similarity helper                         |

## Fallback mode

`app/inference.py` loads `models/best_model.pt` if it exists; otherwise it
runs in **fallback mode**. Fallback predictions are deterministic and based
on filename keywords. Responses include `"model_status":
"fallback_no_trained_model"` so clients can tell that real inference did not
happen. This makes the service runnable end-to-end immediately after
`pip install` — without training a model first.

## Extensibility notes

- **Better backbone:** swap the small CNN for `torchvision.models.resnet18`
  / `efficientnet_b0` with `pretrained=True`. Keep `get_embedding` /
  `forward_with_embedding` on the wrapper class so the rest of the pipeline
  is unchanged.
- **Real reasoning:** replace `app/reasoning.py` with an LLM call (Claude,
  OpenAI, etc.) using the predicted class, top-k confidences, and text
  context as the prompt. The interface (`reason(...) -> ReasoningResult`)
  stays stable.
- **Similarity search:** persist `get_embedding(...)` outputs into pgvector,
  Pinecone, or Weaviate, and add a `/similar` endpoint that runs a kNN
  query.
- **Observability:** wire `prometheus_client` into a `/metrics` endpoint to
  expose latency / request counters.
