## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Activating uv removes the need of the prefix `uv run`:
```bash
source 
```

## Train one single-organ model

```bash
uv run python -m scripts.train_single \
    --architecture deeplabv3 --organ liver --epochs 100
```

Replace deeplabv3 with segformer to use SegFormer.

## Train all models

Trains 22 single-organ models and 2 combined models.

```bash
uv run python -m scripts.train_all --epochs 100
```

## Train one combined model

Trains one shared-encoder model covering all eleven organs.

```bash
uv run python -m scripts.train_multi \
    --architectures deeplabv3 --epochs 100 --batch-size 1
```
## Arguments

```bash
usage: python -m scripts.train_single [-h | --help]
       [--organ ORGAN] [--architecture {deeplabv3,segformer}]
       [--epochs EPOCHS] [--batch-size BATCH_SIZE]
       [--height HEIGHT] [--width WIDTH] [--num-workers NUM_WORKERS]
       [--device DEVICE] [--eval-split {train,test,both}]
       [--output-dir OUTPUT_DIR] [--fresh | --evaluate-only]
```

The default settings, where no arguments are specified is equivalent to running:
```bash
python -m scripts.train_single \
  --organ liver --architecture deeplabv3 \
  --epochs 100 --batch-size 2 --height 512 --width 640 \
  --num-workers 0 --device auto --eval-split train \
  --output-dir checkpoints
  ```