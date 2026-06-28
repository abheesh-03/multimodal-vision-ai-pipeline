# Sample dataset directory

This folder follows the standard `torchvision.datasets.ImageFolder` layout:

```text
data/sample/
├── event/      # game moments, press conferences, celebrations
├── person/     # athletes, coaches, staff, fans
├── logo/       # sponsor logos, team marks, broadcast graphics
└── product/    # merchandise, equipment, promotional items
```

The class subdirectories are committed empty on purpose. To train your own
classifier, drop a handful of `.jpg`/`.png` images into each class folder
and run:

```bash
python src/train.py --data_dir data/sample --epochs 5 --batch_size 16
```

If you do not add any images, training and evaluation exit with a clear
error message rather than a confusing stack trace. The FastAPI service is
still usable in **fallback mode** — see `docs/api_examples.md`.

The `data/examples/` folder is a convenient place to drop a single image
for `src/predict.py` smoke tests.
