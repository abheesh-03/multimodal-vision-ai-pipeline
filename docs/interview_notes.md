# Interview Framing

This is a portfolio-level project.

It demonstrates PyTorch, FastAPI model serving, vision inference, and downstream content tagging.

It is **not** a production sports highlight detection system.

The sports connection is content operations:

- classify media assets
- extract visual features
- generate structured metadata
- support search and publishing workflows

My strongest area remains AI agents, RAG, backend APIs, and production integration.

This project helped me build computer vision depth and understand how vision outputs can support sports media workflows.

## What I can confidently talk about

- Why the model is structured as conv -> pool -> conv -> pool -> conv ->
  adaptive pool -> linear -> dropout -> linear, and how the penultimate
  linear layer doubles as a 128-d embedding for similarity search.
- Why the API has a deterministic fallback path when no trained model
  exists, and why returning `"model_status": "fallback_no_trained_model"`
  is more honest than silently mocking a real prediction.
- The trade-off between a small custom CNN (fast, easy to explain) and a
  pretrained ResNet/EfficientNet (more accurate, brings ImageNet priors).
- How the reasoning layer is intentionally rule-based — the same interface
  could be backed by an LLM call, and the rest of the pipeline would not
  change.
- How `evaluate.py` reports macro-averaged precision/recall/F1 in addition
  to accuracy, because class balance is rarely guaranteed in real content
  pipelines.

## What I will not overstate

- I did not build a production sports CV system.
- I did not collect or label a real dataset for this repo; the included
  `data/sample/` is empty by design — bring your own images.
- The reasoning layer is rule-based, not an LLM.
- Top-1 accuracy on a tiny dataset is not a meaningful benchmark.
