from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


IMAGENET_EIGVAL = torch.tensor([0.2175, 0.0188, 0.0045])
IMAGENET_EIGVEC = torch.tensor(
    [
        [-0.5675, 0.7192, 0.4009],
        [-0.5808, -0.0045, -0.8140],
        [-0.5836, -0.6948, 0.4203],
    ]
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Lighting:
    """PCA-based RGB lighting noise from AlexNet."""

    def __init__(
        self,
        alpha_std: float = 0.1,
        eigval: torch.Tensor = IMAGENET_EIGVAL,
        eigvec: torch.Tensor = IMAGENET_EIGVEC,
    ) -> None:
        self.alpha_std = alpha_std
        self.eigval = eigval
        self.eigvec = eigvec

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.alpha_std <= 0:
            return img
        alpha = img.new_empty(3).normal_(0.0, self.alpha_std)
        eigval = self.eigval.to(device=img.device, dtype=img.dtype)
        eigvec = self.eigvec.to(device=img.device, dtype=img.dtype)
        rgb = torch.mv(eigvec, alpha * eigval)
        return img + rgb.view(3, 1, 1)


class HFDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, transform) -> None:
        self.hf_dataset = hf_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: int):
        sample = self.hf_dataset[index]
        image = sample["image"].convert("RGB")
        label = int(sample["label"])
        return self.transform(image), label


def build_train_transform(image_size: int = 224, resize_size: int = 256) -> transforms.Compose:
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            Lighting(alpha_std=0.1),
            normalize,
        ]
    )


def build_val_transform(image_size: int = 224, resize_size: int = 256) -> transforms.Compose:
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


def build_tencrop_transform(image_size: int = 224, resize_size: int = 256) -> transforms.Compose:
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def stack_crops(crops):
        return torch.stack([normalize(transforms.ToTensor()(crop)) for crop in crops], dim=0)

    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.TenCrop(image_size),
            transforms.Lambda(stack_crops),
        ]
    )


def build_train_loader(
    data_root: str | Path,
    batch_size: int,
    workers: int,
    image_size: int = 224,
    resize_size: int = 256,
    pin_memory: bool = True,
) -> DataLoader:
    train_dir = Path(data_root) / "train"
    dataset = datasets.ImageFolder(train_dir, transform=build_train_transform(image_size, resize_size))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
        drop_last=True,
    )


def build_eval_loader(
    data_root: str | Path,
    split: str,
    batch_size: int,
    workers: int,
    image_size: int = 224,
    resize_size: int = 256,
    tencrop_eval: bool = False,
    pin_memory: bool = True,
) -> DataLoader:
    split_dir = Path(data_root) / split
    transform = build_tencrop_transform(image_size, resize_size) if tencrop_eval else build_val_transform(
        image_size, resize_size
    )
    dataset = datasets.ImageFolder(split_dir, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )


def build_val_loader(
    data_root: str | Path,
    batch_size: int,
    workers: int,
    image_size: int = 224,
    resize_size: int = 256,
    tencrop_eval: bool = False,
    pin_memory: bool = True,
) -> DataLoader:
    return build_eval_loader(
        data_root=data_root,
        split="val",
        batch_size=batch_size,
        workers=workers,
        image_size=image_size,
        resize_size=resize_size,
        tencrop_eval=tencrop_eval,
        pin_memory=pin_memory,
    )


def _load_hf_split_with_token(
    dataset_name: str,
    split: str,
    cache_dir: str | None = None,
    token: str | None = None,
):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "Hugging Face datasets is not installed. Install with `pip install datasets`."
        ) from error
    candidates = [dataset_name]
    # Backward-compat: older examples use `imagenet-1k`, but Hub path may be namespaced.
    if dataset_name == "imagenet-1k":
        candidates.append("ILSVRC/imagenet-1k")

    last_error = None
    for candidate in candidates:
        try:
            return load_dataset(candidate, split=split, cache_dir=cache_dir, token=token)
        except Exception as error:
            last_error = error
    assert last_error is not None
    raise last_error


def build_hf_train_loader(
    dataset_name: str,
    split: str,
    batch_size: int,
    workers: int,
    image_size: int = 224,
    resize_size: int = 256,
    pin_memory: bool = True,
    cache_dir: str | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    token: str | None = None,
) -> DataLoader:
    hf_dataset = _load_hf_split_with_token(
        dataset_name=dataset_name, split=split, cache_dir=cache_dir, token=token
    )
    if max_samples is not None and max_samples > 0 and len(hf_dataset) > max_samples:
        hf_dataset = hf_dataset.shuffle(seed=seed).select(range(max_samples))
    dataset = HFDatasetWrapper(hf_dataset=hf_dataset, transform=build_train_transform(image_size, resize_size))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
        drop_last=True,
    )


def build_hf_eval_loader(
    dataset_name: str,
    split: str,
    batch_size: int,
    workers: int,
    image_size: int = 224,
    resize_size: int = 256,
    tencrop_eval: bool = False,
    pin_memory: bool = True,
    cache_dir: str | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    token: str | None = None,
) -> DataLoader:
    hf_dataset = _load_hf_split_with_token(
        dataset_name=dataset_name, split=split, cache_dir=cache_dir, token=token
    )
    if max_samples is not None and max_samples > 0 and len(hf_dataset) > max_samples:
        hf_dataset = hf_dataset.shuffle(seed=seed).select(range(max_samples))
    transform = build_tencrop_transform(image_size, resize_size) if tencrop_eval else build_val_transform(
        image_size, resize_size
    )
    dataset = HFDatasetWrapper(hf_dataset=hf_dataset, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )
