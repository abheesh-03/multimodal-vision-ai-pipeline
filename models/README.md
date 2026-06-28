# Models directory

Trained checkpoints land here:

- `best_model.pt` — best-validation-accuracy checkpoint written by
  `src/train.py`. State dict + `class_names` + `num_classes`.
- `class_names.json` — ordered list of class names, written alongside the
  checkpoint so the API can stay in sync.
- `metrics.json` — accuracy / precision / recall / F1 from
  `src/evaluate.py`.

The PyTorch weight files (`*.pt`, `*.pth`, `*.bin`) and `metrics.json` are
gitignored — only this README is committed. If `best_model.pt` is missing,
the FastAPI service runs in fallback mode and labels responses with
`"model_status": "fallback_no_trained_model"`.
