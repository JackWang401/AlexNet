# AlexNet (2012) Single-GPU Reproduction

This repo provides a Python/PyTorch implementation of the main algorithms from
"ImageNet Classification with Deep Convolutional Neural Networks" adapted to
single-GPU training (no 2-GPU channel split).

## Implemented algorithms

- AlexNet architecture with ReLU, LRN, overlapping max-pooling, dropout.
- Single-GPU variant (all convolutions use `groups=1`).
- Paper-style weight/bias initialization (selected layers with bias=1).
- ImageNet augmentation pipeline:
  - Resize to 256, random 224 crop, random horizontal flip.
  - PCA lighting color jitter.
- Validation pipelines:
  - Single center crop.
  - Optional 10-crop testing.
- SGD with momentum and weight decay.
- Learning-rate schedules: multi-step or plateau.
- AMP (optional), checkpointing, resume training.

## Dataset layout

Use ImageNet in standard folder format:

```text
<data-root>/
  train/
    n01440764/
      *.JPEG
    ...
  val/
    n01440764/
      *.JPEG
    ...
```

## Train (single GPU)

```bash
python3 train.py \
  --data-root /path/to/imagenet \
  --output-dir runs/alexnet_single_gpu \
  --epochs 90 \
  --batch-size 128 \
  --val-batch-size 128 \
  --workers 8 \
  --tencrop-eval
```

Train with Hugging Face dataset (`load_dataset("ILSVRC/imagenet-1k")`):

```bash
python3 train.py \
  --data-source hf \
  --hf-dataset-name ILSVRC/imagenet-1k \
  --hf-train-split train \
  --hf-val-split validation \
  --output-dir runs/alexnet_hf \
  --epochs 90 \
  --batch-size 128 \
  --val-batch-size 128 \
  --workers 8 \
  --device auto
```

`ILSVRC/imagenet-1k` on Hugging Face is gated. Authenticate first:

```bash
huggingface-cli login
```

or pass token explicitly:

```bash
--hf-token <your_hf_token>
```

Useful for quick checks before full training:

```bash
python3 train.py \
  --data-source hf \
  --hf-dataset-name ILSVRC/imagenet-1k \
  --hf-train-max-samples 5000 \
  --hf-val-max-samples 1000 \
  --output-dir runs/alexnet_hf_quick \
  --epochs 5 \
  --batch-size 64 \
  --val-batch-size 64 \
  --workers 4 \
  --device auto
```

Notes:
- Uses `--device auto` by default:
  - CUDA GPU if available
  - Otherwise Apple Silicon GPU (`mps`) if available
  - Otherwise CPU
- On M1/M2/M3/M4 Mac, you can force Apple GPU with `--device mps`.
- To disable mixed precision, add `--no-amp`.

## Evaluate

```bash
python3 evaluate.py \
  --data-root /path/to/imagenet \
  --checkpoint runs/alexnet_single_gpu/checkpoint_best.pth \
  --batch-size 128 \
  --workers 8 \
  --tencrop-eval
```

Evaluate with Hugging Face validation split:

```bash
python3 evaluate.py \
  --data-source hf \
  --hf-dataset-name ILSVRC/imagenet-1k \
  --checkpoint runs/alexnet_hf/checkpoint_best.pth \
  --split val \
  --batch-size 128 \
  --workers 8 \
  --device auto
```

## Internal Visualizations

At the end of training, the script saves:

- `conv1_kernels_final.png`: all 96 conv1 kernels.
- `lrn_before.png`: activation maps before first LRN.
- `lrn_after.png`: activation maps after first LRN.
- `lrn_ratio.png`: per-channel attenuation ratio (`after / before`).
- `lrn_stats.txt`: LRN formula and summary stats.

These files are written to your `--output-dir`.

LRN intuition:
- LRN normalizes a channel activation by neighboring channel energy at the same `(x, y)` location.
- Strong responses are slightly suppressed when neighboring channels are also strong.
- Compare `lrn_before.png` and `lrn_after.png`; `lrn_ratio.png` shows how much each channel was scaled.

To also save kernel snapshots during training (for process tracking), add:

```bash
--kernel-snapshot-every 1
```

## Download Labeled Sample Images And Evaluate

Download a small labeled subset (80 images across 10 ImageNet synset classes):

```bash
mkdir -p external_data
curl -L -o external_data/imagenette2-160.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
curl -L -o external_data/imagenet_class_index.json https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json
```

Then extract a compact sample into `labeled_eval/val/<synset>/` and evaluate:

```bash
python3 evaluate_labeled.py \
  --images-root labeled_eval/val \
  --class-index-file external_data/imagenet_class_index.json \
  --checkpoint runs/alexnet_single_gpu/checkpoint_best.pth \
  --device auto
```

## Download Full ImageNet (Requires Large Disk)

Use the resumable downloader script:

```bash
./scripts/download_imagenet_full.sh /path/to/large_storage/imagenet_full
```

Notes:
- Requires roughly 150GiB+ free space.
- It downloads:
  - `ILSVRC2012_img_train.tar`
  - `ILSVRC2012_img_val.tar`
  - `ILSVRC2012_devkit_t12.tar.gz`

## Build A Small Starter Split (100/30/50)

Create a balanced mini dataset from `external_data/imagenette2-160.tgz`:

```bash
python3 scripts/create_small_imagenette_split.py \
  --archive external_data/imagenette2-160.tgz \
  --out-root data/imagenette_small \
  --train-samples 100 \
  --val-samples 30 \
  --test-samples 50
```

Train:

```bash
python3 train.py \
  --data-root data/imagenette_small \
  --output-dir runs/alexnet_small \
  --epochs 20 \
  --batch-size 16 \
  --val-batch-size 16 \
  --device auto
```

Evaluate on test split:

```bash
python3 evaluate.py \
  --data-root data/imagenette_small \
  --checkpoint runs/alexnet_small/checkpoint_best.pth \
  --split test \
  --batch-size 16 \
  --device auto
```
