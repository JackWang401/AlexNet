from __future__ import annotations

import argparse
import os

import torch
from torch import nn

from .data import build_eval_loader, build_hf_eval_loader
from .model import AlexNet2012SingleGPU
from .train import evaluate, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AlexNet (single GPU) on ImageNet.")
    parser.add_argument("--data-root", type=str, default="", help="ImageFolder root with val/test.")
    parser.add_argument("--data-source", type=str, default="imagefolder", choices=["imagefolder", "hf"])
    parser.add_argument("--hf-dataset-name", type=str, default="ILSVRC/imagenet-1k")
    parser.add_argument("--hf-cache-dir", type=str, default="")
    parser.add_argument("--hf-token", type=str, default="")
    parser.add_argument("--hf-max-samples", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--tencrop-eval", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: auto, cuda, cuda:0, mps, or cpu.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    if args.data_source == "imagefolder" and not args.data_root:
        raise ValueError("--data-root is required when --data-source imagefolder")

    model = AlexNet2012SingleGPU(num_classes=1000).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)

    if args.data_source == "hf":
        hf_split = "validation"
        if args.split == "test":
            print("HF `imagenet-1k` has no labeled test split; using `validation` for --split test.")
        try:
            loader = build_hf_eval_loader(
                dataset_name=args.hf_dataset_name,
                split=hf_split,
                batch_size=args.batch_size,
                workers=args.workers,
                image_size=args.image_size,
                resize_size=args.resize_size,
                tencrop_eval=args.tencrop_eval,
                pin_memory=device.type == "cuda",
                cache_dir=args.hf_cache_dir or None,
                max_samples=args.hf_max_samples if args.hf_max_samples > 0 else None,
                token=args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"),
            )
        except Exception as error:
            message = str(error).lower()
            if "gated dataset" in message or "auth" in message or "token" in message:
                raise RuntimeError(
                    "Failed to load gated HF dataset. Authenticate first with `huggingface-cli login` "
                    "or pass `--hf-token <token>`."
                ) from error
            raise
    else:
        loader = build_eval_loader(
            data_root=args.data_root,
            split=args.split,
            batch_size=args.batch_size,
            workers=args.workers,
            image_size=args.image_size,
            resize_size=args.resize_size,
            tencrop_eval=args.tencrop_eval,
            pin_memory=device.type == "cuda",
        )

    criterion = nn.CrossEntropyLoss().to(device)
    stats = evaluate(model=model, loader=loader, criterion=criterion, device=device)
    print(
        f"Validation: Loss {stats.loss:.4f}, Top-1 {stats.top1:.2f}, Top-5 {stats.top5:.2f} "
        f"(TenCrop={args.tencrop_eval})"
    )


if __name__ == "__main__":
    main()
