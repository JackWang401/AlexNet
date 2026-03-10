from __future__ import annotations

import argparse
import random
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a small balanced Imagenette split in ImageFolder format."
    )
    parser.add_argument(
        "--archive",
        type=str,
        default="external_data/imagenette2-160.tgz",
        help="Path to imagenette2-160.tgz",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="data/imagenette_small",
        help="Output root with train/val/test folders.",
    )
    parser.add_argument("--train-samples", type=int, default=100)
    parser.add_argument("--val-samples", type=int, default=30)
    parser.add_argument("--test-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def split_member_info(member_name: str) -> tuple[str, str]:
    # imagenette2-160/<split>/<synset>/<image>.JPEG
    parts = member_name.split("/")
    if len(parts) < 4:
        raise ValueError(f"Unexpected archive path: {member_name}")
    return parts[1], parts[2]


def balanced_counts(total: int, classes: list[str]) -> dict[str, int]:
    base = total // len(classes)
    remainder = total % len(classes)
    counts = {cls: base for cls in classes}
    for cls in classes[:remainder]:
        counts[cls] += 1
    return counts


def collect_members(archive_path: Path) -> tuple[dict[str, list[tarfile.TarInfo]], dict[str, list[tarfile.TarInfo]]]:
    train = defaultdict(list)
    val = defaultdict(list)
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            lower = member.name.lower()
            if not (lower.endswith(".jpeg") or lower.endswith(".jpg")):
                continue
            split, synset = split_member_info(member.name)
            if split == "train":
                train[synset].append(member)
            elif split == "val":
                val[synset].append(member)
    return train, val


def choose_members(
    grouped: dict[str, list[tarfile.TarInfo]],
    counts: dict[str, int],
    rng: random.Random,
) -> list[tarfile.TarInfo]:
    chosen: list[tarfile.TarInfo] = []
    for synset, need in counts.items():
        candidates = grouped.get(synset, [])
        if len(candidates) < need:
            raise RuntimeError(f"Not enough samples for class {synset}: need {need}, have {len(candidates)}")
        picked = rng.sample(candidates, need)
        chosen.extend(picked)
    return chosen


def extract_members(archive_path: Path, members: list[tarfile.TarInfo], out_split_root: Path) -> None:
    out_split_root.mkdir(parents=True, exist_ok=True)
    by_name = {m.name: m for m in members}
    with tarfile.open(archive_path, "r:gz") as tf:
        for name, member in by_name.items():
            _, synset = split_member_info(name)
            out_dir = out_split_root / synset
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = Path(name).name
            out_path = out_dir / filename
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, open(out_path, "wb") as dst:
                dst.write(src.read())


def main() -> None:
    args = parse_args()
    archive = Path(args.archive)
    out_root = Path(args.out_root)
    rng = random.Random(args.seed)

    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")

    train_members, val_members = collect_members(archive)
    classes = sorted(set(train_members.keys()) & set(val_members.keys()))
    if not classes:
        raise RuntimeError("Could not find class folders in archive.")

    train_counts = balanced_counts(args.train_samples, classes)
    val_counts = balanced_counts(args.val_samples, classes)
    test_counts = balanced_counts(args.test_samples, classes)

    chosen_train = choose_members(train_members, train_counts, rng)
    chosen_val_and_test = choose_members(
        val_members, {cls: val_counts[cls] + test_counts[cls] for cls in classes}, rng
    )

    # Split sampled val pool into val and test per class.
    per_class_pool: dict[str, list[tarfile.TarInfo]] = defaultdict(list)
    for member in chosen_val_and_test:
        _, synset = split_member_info(member.name)
        per_class_pool[synset].append(member)

    chosen_val: list[tarfile.TarInfo] = []
    chosen_test: list[tarfile.TarInfo] = []
    for synset in classes:
        pool = per_class_pool[synset]
        rng.shuffle(pool)
        v = val_counts[synset]
        chosen_val.extend(pool[:v])
        chosen_test.extend(pool[v : v + test_counts[synset]])

    # Clean and recreate output split folders.
    for split in ["train", "val", "test"]:
        split_dir = out_root / split
        if split_dir.exists():
            shutil.rmtree(split_dir)

    extract_members(archive, chosen_train, out_root / "train")
    extract_members(archive, chosen_val, out_root / "val")
    extract_members(archive, chosen_test, out_root / "test")

    print(f"Created small dataset at: {out_root.resolve()}")
    print(
        f"Counts: train={len(chosen_train)} val={len(chosen_val)} test={len(chosen_test)} "
        f"(classes={len(classes)})"
    )
    print("Per-class counts:")
    for synset in classes:
        print(
            f"{synset}: train={train_counts[synset]} "
            f"val={val_counts[synset]} test={test_counts[synset]}"
        )


if __name__ == "__main__":
    main()
