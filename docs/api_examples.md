# API Examples

All examples assume the service is running locally on port 8000.

## Health check

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "service": "multimodal-vision-ai-pipeline"
}
```

## Service banner

```bash
curl http://localhost:8000/
```

## Model info

```bash
curl http://localhost:8000/model/info
```

Example response (no trained model yet):

```json
{
  "model_path": "models/best_model.pt",
  "model_loaded": false,
  "fallback_mode": true,
  "class_names": ["event", "logo", "person", "product"],
  "model_version": "local-cnn-v1",
  "embedding_dim": 128
}
```

## Image-only prediction

```bash
curl -X POST "http://localhost:8000/predict/image" \
  -F "file=@data/examples/sample.jpg"
```

## Multi-modal prediction (image + text context)

```bash
curl -X POST "http://localhost:8000/predict/multimodal" \
  -F "file=@data/examples/sample.jpg" \
  -F "text_context=Championship celebration after final match"
```

Example response:

```json
{
  "image_class": "event",
  "confidence": 0.91,
  "visual_tags": ["event", "crowd", "sports", "media", "championship", "celebration"],
  "content_summary": "Sports event image likely related to a live or post-game moment. Context: Championship celebration after final match",
  "recommended_workflow": "content_tagging_review",
  "model_version": "local-cnn-v1",
  "model_status": "ok",
  "top_k": [
    {"class": "event", "confidence": 0.91},
    {"class": "person", "confidence": 0.06},
    {"class": "logo", "confidence": 0.02}
  ],
  "embedding_dim": 128,
  "text_context": "Championship celebration after final match"
}
```

## Notes

- When `models/best_model.pt` is missing, responses include
  `"model_status": "fallback_no_trained_model"` and the class is inferred
  from filename keywords. This is intentional — the API is meant to be
  runnable before you train anything.
- Interactive docs live at <http://localhost:8000/docs>.
