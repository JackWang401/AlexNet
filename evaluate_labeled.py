from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from alexnet.data import build_val_transform
from alexnet.model import AlexNet2012SingleGPU
from alexnet.train import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AlexNet checkpoint on labeled images by synset folder.")
    parser.add_argument("--images-root", type=str, required=True, help="Folder with <synset>/*.jpg.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path.")
    parser.add_argument(
        "--class-index-file",
        type=str,
        default="external_data/imagenet_class_index.json",
        help="ImageNet class index JSON: {idx: [synset, label]}.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--print-samples", type=int, default=10)
    return parser.parse_args()


def load_imagenet_mapping(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    content = path.read_text(encoding="utf-8").strip()

    # Preferred format: {"0": ["n01440764", "tench"], ...}
    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            synset_to_idx: dict[str, int] = {}
            idx_to_label: dict[int, str] = {}
            for key, value in obj.items():
                idx = int(key)
                if isinstance(value, list) and len(value) >= 2:
                    synset = str(value[0])
                    label = str(value[1])
                else:
                    continue
                synset_to_idx[synset] = idx
                idx_to_label[idx] = label
            if synset_to_idx:
                return synset_to_idx, idx_to_label
    except json.JSONDecodeError:
        pass

    # Fallback format: "<label>,<synset>" per line.
    synset_to_idx = {}
    idx_to_label = {}
    for idx, line in enumerate(content.splitlines()):
        line = line.strip()
        if not line:
            continue
        label, synset = line.rsplit(",", 1)
        synset_to_idx[synset] = idx
        idx_to_label[idx] = label
    if not synset_to_idx:
        raise ValueError(f"Could not parse class-index file: {path}")
    return synset_to_idx, idx_to_label


class LabeledImageDataset(Dataset):
    def __init__(self, images_root: Path, synset_to_idx: dict[str, int], image_size: int, resize_size: int) -> None:
        self.transform = build_val_transform(image_size=image_size, resize_size=resize_size)
        self.samples: list[tuple[Path, int]] = []
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for synset_dir in sorted(p for p in images_root.iterdir() if p.is_dir()):
            synset = synset_dir.name
            if synset not in synset_to_idx:
                continue
            target_idx = synset_to_idx[synset]
            for path in sorted(synset_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in valid_exts:
                    self.samples.append((path, target_idx))

        if not self.samples:
            raise RuntimeError(f"No valid labeled images found in {images_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        path, target = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
        tensor = self.transform(img)
        return tensor, target, str(path)


def collate_fn(batch: list[tuple[torch.Tensor, int, str]]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = torch.tensor([item[1] for item in batch], dtype=torch.long)
    paths = [item[2] for item in batch]
    return images, targets, paths


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    mapping_path = Path(args.class_index_file)
    synset_to_idx, idx_to_label = load_imagenet_mapping(mapping_path)

    dataset = LabeledImageDataset(
        images_root=Path(args.images_root),
        synset_to_idx=synset_to_idx,
        image_size=args.image_size,
        resize_size=args.resize_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )
    print(f"Evaluating {len(dataset)} images from {args.images_root}")

    model = AlexNet2012SingleGPU(num_classes=1000).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    top1_correct = 0
    top5_correct = 0
    total = 0
    shown = 0

    with torch.no_grad():
        for images, targets, paths in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            top5 = logits.topk(5, dim=1).indices.cpu()
            targets_cpu = targets.cpu()

            top1_pred = top5[:, 0]
            top1_correct += (top1_pred == targets_cpu).sum().item()
            top5_correct += top5.eq(targets_cpu.view(-1, 1)).any(dim=1).sum().item()
            total += targets_cpu.size(0)

            if shown < args.print_samples:
                limit = min(targets_cpu.size(0), args.print_samples - shown)
                for i in range(limit):
                    target_idx = int(targets_cpu[i].item())
                    pred_idx = int(top1_pred[i].item())
                    print(
                        f"[{shown + 1}] {paths[i]} | "
                        f"target={target_idx}:{idx_to_label.get(target_idx, '?')} | "
                        f"pred={pred_idx}:{idx_to_label.get(pred_idx, '?')}"
                    )
                    shown += 1

    top1 = 100.0 * top1_correct / total
    top5 = 100.0 * top5_correct / total
    print(f"Results on {total} labeled images: Top-1={top1:.2f}% Top-5={top5:.2f}%")


if __name__ == "__main__":
    main()
