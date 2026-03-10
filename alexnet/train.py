from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torchvision.utils import save_image

from .data import build_hf_eval_loader, build_hf_train_loader, build_train_loader, build_val_loader
from .model import AlexNet2012SingleGPU


@dataclass
class EpochStats:
    loss: float
    top1: float
    top5: float


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple[int, ...] = (1, 5)) -> list[torch.Tensor]:
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        result = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            result.append(correct_k.mul_(100.0 / batch_size))
        return result


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    epoch: int,
    print_freq: int = 50,
) -> EpochStats:
    model.train()

    batch_time = AverageMeter()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()
    start = time.time()
    use_amp = scaler is not None and device.type == "cuda"

    for step, (images, target) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            output = model(images)
            loss = criterion(output, target)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(acc1.item(), batch_size)
        top5_meter.update(acc5.item(), batch_size)
        batch_time.update(time.time() - start)
        start = time.time()

        if step % print_freq == 0:
            print(
                f"Epoch [{epoch}] Step [{step}/{len(loader)}] "
                f"Time {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                f"Loss {loss_meter.val:.4f} ({loss_meter.avg:.4f}) "
                f"Top1 {top1_meter.val:.2f} ({top1_meter.avg:.2f}) "
                f"Top5 {top5_meter.val:.2f} ({top5_meter.avg:.2f})"
            )

    return EpochStats(loss=loss_meter.avg, top1=top1_meter.avg, top5=top5_meter.avg)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochStats:
    model.eval()

    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    for images, target in loader:
        target = target.to(device, non_blocking=True)

        if images.ndim == 5:
            # TenCrop case: (B, 10, C, H, W)
            bsz, ncrops, c, h, w = images.shape
            images = images.reshape(-1, c, h, w).to(device, non_blocking=True)
            logits = model(images).reshape(bsz, ncrops, -1).mean(dim=1)
        else:
            images = images.to(device, non_blocking=True)
            logits = model(images)

        loss = criterion(logits, target)
        acc1, acc5 = accuracy(logits, target, topk=(1, 5))
        batch_size = target.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(acc1.item(), batch_size)
        top5_meter.update(acc5.item(), batch_size)

    return EpochStats(loss=loss_meter.avg, top1=top1_meter.avg, top5=top5_meter.avg)


def save_checkpoint(state: dict, out_dir: Path, is_best: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "checkpoint_latest.pth"
    torch.save(state, latest_path)
    torch.save(state, out_dir / f"checkpoint_epoch_{state['epoch']:03d}.pth")
    if is_best:
        torch.save(state, out_dir / "checkpoint_best.pth")


@torch.no_grad()
def save_conv1_kernels(model: nn.Module, out_dir: Path, name: str = "conv1_kernels_final.png") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    conv1 = model.features[0]
    if not isinstance(conv1, nn.Conv2d):
        raise RuntimeError("Expected first feature layer to be Conv2d.")
    kernels = conv1.weight.detach().cpu()
    # Shape: (96, 3, 11, 11). Save as a grid to inspect learned edges/colors.
    save_path = out_dir / name
    save_image(kernels, str(save_path), nrow=12, normalize=True, scale_each=True)
    return save_path


@torch.no_grad()
def save_lrn_visualization(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = next(iter(loader))
    images = batch[0]
    if images.ndim == 5:
        # TenCrop case: use first crop for visualization.
        images = images[:, 0, :, :, :]
    x = images[:1].to(device)

    conv1 = model.features[0]
    relu1 = model.features[1]
    lrn1 = model.features[2]

    if not isinstance(conv1, nn.Conv2d):
        raise RuntimeError("Expected conv1 at features[0].")
    before = relu1(conv1(x))
    after = lrn1(before)

    num_channels = min(24, before.shape[1])
    before_maps = before[0, :num_channels].detach().cpu().unsqueeze(1)
    after_maps = after[0, :num_channels].detach().cpu().unsqueeze(1)
    ratio_maps = (after_maps / (before_maps + 1e-6)).clamp(0.0, 2.0) / 2.0

    before_path = out_dir / "lrn_before.png"
    after_path = out_dir / "lrn_after.png"
    ratio_path = out_dir / "lrn_ratio.png"
    stats_path = out_dir / "lrn_stats.txt"

    save_image(before_maps, str(before_path), nrow=6, normalize=True, scale_each=True)
    save_image(after_maps, str(after_path), nrow=6, normalize=True, scale_each=True)
    save_image(ratio_maps, str(ratio_path), nrow=6, normalize=False, scale_each=False)

    before_mean = before.abs().mean().item()
    after_mean = after.abs().mean().item()
    with open(stats_path, "w", encoding="utf-8") as file:
        file.write("LRN Formula:\n")
        file.write("b_i = a_i / (k + alpha * avg_pool_channel(a^2))^beta\n")
        file.write("Here, `before` is a_i after ReLU, and `after` is b_i after LRN.\n\n")
        file.write(f"mean(|before|): {before_mean:.6f}\n")
        file.write(f"mean(|after|):  {after_mean:.6f}\n")
        file.write(f"mean(|after|/|before|): {(after_mean / (before_mean + 1e-12)):.6f}\n")

    return [before_path, after_path, ratio_path, stats_path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AlexNet (single GPU) on ImageNet.")
    parser.add_argument("--data-root", type=str, default="", help="ImageFolder root with train/ and val/.")
    parser.add_argument("--data-source", type=str, default="imagefolder", choices=["imagefolder", "hf"])
    parser.add_argument("--hf-dataset-name", type=str, default="ILSVRC/imagenet-1k")
    parser.add_argument("--hf-train-split", type=str, default="train")
    parser.add_argument("--hf-val-split", type=str, default="validation")
    parser.add_argument("--hf-cache-dir", type=str, default="")
    parser.add_argument("--hf-token", type=str, default="")
    parser.add_argument("--hf-train-max-samples", type=int, default=0)
    parser.add_argument("--hf-val-max-samples", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="runs/alexnet_single_gpu")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--scheduler", type=str, default="step", choices=["step", "plateau"])
    parser.add_argument("--milestones", type=int, nargs="+", default=[30, 60, 80])
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--plateau-patience", type=int, default=3)
    parser.add_argument("--tencrop-eval", action="store_true", help="Use 10-crop validation.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument(
        "--kernel-snapshot-every",
        type=int,
        default=0,
        help="If >0, save conv1 kernels every N epochs.",
    )
    parser.add_argument(
        "--skip-visualization",
        action="store_true",
        help="Skip end-of-training kernel/LRN visualizations.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: auto, cuda, cuda:0, mps, or cpu.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    device_arg = device_arg.lower()
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device_arg.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. Use --device cpu or install CUDA.")
        return torch.device("cuda:0" if device_arg == "cuda" else device_arg)
    if device_arg == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS is not available. Use --device auto/cpu or install a PyTorch build with MPS.")
        return torch.device("mps")
    return torch.device(device_arg)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    if args.data_source == "imagefolder" and not args.data_root:
        raise ValueError("--data-root is required when --data-source imagefolder")

    model = AlexNet2012SingleGPU(num_classes=1000).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=args.milestones, gamma=args.gamma
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=args.gamma, patience=args.plateau_patience
        )

    if args.data_source == "hf":
        cache_dir = args.hf_cache_dir or None
        hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        try:
            train_loader = build_hf_train_loader(
                dataset_name=args.hf_dataset_name,
                split=args.hf_train_split,
                batch_size=args.batch_size,
                workers=args.workers,
                image_size=args.image_size,
                resize_size=args.resize_size,
                pin_memory=device.type == "cuda",
                cache_dir=cache_dir,
                max_samples=args.hf_train_max_samples if args.hf_train_max_samples > 0 else None,
                seed=args.seed,
                token=hf_token,
            )
            val_loader = build_hf_eval_loader(
                dataset_name=args.hf_dataset_name,
                split=args.hf_val_split,
                batch_size=args.val_batch_size,
                workers=args.workers,
                image_size=args.image_size,
                resize_size=args.resize_size,
                tencrop_eval=args.tencrop_eval,
                pin_memory=device.type == "cuda",
                cache_dir=cache_dir,
                max_samples=args.hf_val_max_samples if args.hf_val_max_samples > 0 else None,
                seed=args.seed,
                token=hf_token,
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
        train_loader = build_train_loader(
            data_root=args.data_root,
            batch_size=args.batch_size,
            workers=args.workers,
            image_size=args.image_size,
            resize_size=args.resize_size,
            pin_memory=device.type == "cuda",
        )
        val_loader = build_val_loader(
            data_root=args.data_root,
            batch_size=args.val_batch_size,
            workers=args.workers,
            image_size=args.image_size,
            resize_size=args.resize_size,
            tencrop_eval=args.tencrop_eval,
            pin_memory=device.type == "cuda",
        )

    scaler = None
    if device.type == "cuda" and not args.no_amp:
        scaler = torch.amp.GradScaler("cuda")

    start_epoch = 1
    best_top1 = 0.0
    out_dir = Path(args.output_dir)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None and checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_top1 = float(checkpoint.get("best_top1", 0.0))
        print(f"Resumed from epoch {start_epoch - 1}, best Top1={best_top1:.2f}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            print_freq=args.print_freq,
        )
        val_stats = evaluate(model=model, loader=val_loader, criterion=criterion, device=device)

        if args.scheduler == "plateau":
            scheduler.step(val_stats.top1)
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch}] "
            f"Train Loss {train_stats.loss:.4f} Top1 {train_stats.top1:.2f} Top5 {train_stats.top5:.2f} | "
            f"Val Loss {val_stats.loss:.4f} Top1 {val_stats.top1:.2f} Top5 {val_stats.top5:.2f} | "
            f"LR {current_lr:.6f}"
        )

        is_best = val_stats.top1 > best_top1
        if is_best:
            best_top1 = val_stats.top1

        save_checkpoint(
            state={
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "best_top1": best_top1,
                "args": vars(args),
            },
            out_dir=out_dir,
            is_best=is_best,
        )

        if args.kernel_snapshot_every > 0 and epoch % args.kernel_snapshot_every == 0:
            save_conv1_kernels(model=model, out_dir=out_dir, name=f"conv1_kernels_epoch_{epoch:03d}.png")

    if not args.skip_visualization:
        kernel_path = save_conv1_kernels(model=model, out_dir=out_dir)
        lrn_paths = save_lrn_visualization(model=model, loader=val_loader, device=device, out_dir=out_dir)
        print(f"Saved conv1 kernel visualization: {kernel_path}")
        print("Saved LRN visualizations:")
        for path in lrn_paths:
            print(f"  - {path}")

    print(f"Training complete. Best Top-1 accuracy: {best_top1:.2f}")


if __name__ == "__main__":
    main()
