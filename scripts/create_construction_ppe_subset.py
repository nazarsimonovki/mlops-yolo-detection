#!/usr/bin/env python3
"""Формування малого YOLO-датасету construction-ppe-small на основі Construction-PPE.

Запуск з кореневої директорії репозиторію:
    python scripts/create_construction_ppe_subset.py
    python scripts/create_construction_ppe_subset.py --train 50 --val 20 --test 20 --overwrite

Скрипт виконує такі дії:
  * відбір заданої кількості зображень із підмножин train, val, test (фіксований seed);
  * копіювання відповідних label-файлів (*.txt);
  * формування test із підмножини val без перетину з val, якщо test у джерелі відсутній;
  * перевірку кожного рядка розмітки (5 значень, допустимий class_id, координати в [0, 1]);
  * створення data.yaml з назвами класів із data.yaml вихідного датасету.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Формування датасету construction-ppe-small")
    parser.add_argument("--source", default="datasets/construction-ppe", help="коренева директорія повного датасету")
    parser.add_argument("--dest", default="datasets/construction-ppe-small", help="коренева директорія нового датасету")
    parser.add_argument("--train", type=int, default=100, help="кількість зображень train")
    parser.add_argument("--val", type=int, default=30, help="кількість зображень val")
    parser.add_argument("--test", type=int, default=30, help="кількість зображень test")
    parser.add_argument("--seed", type=int, default=42, help="seed для відтворюваного відбору")
    parser.add_argument("--overwrite", action="store_true", help="перестворити наявну директорію dest")
    return parser.parse_args()


def load_names(source: Path) -> dict[int, str]:
    """Повертає словник класів із data.yaml вихідного датасету."""
    yaml_path = source / "data.yaml"
    if not yaml_path.exists():
        sys.exit(f"[ПОМИЛКА] Файл {yaml_path} не знайдено.")
    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(k): str(v) for k, v in names.items()}


def labeled_images(source: Path, split: str) -> list[Path]:
    """Повертає зображення підмножини, для яких існує label-файл."""
    images_dir = source / "images" / split
    labels_dir = source / "labels" / split
    if not images_dir.is_dir():
        return []
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    return [p for p in images if (labels_dir / f"{p.stem}.txt").exists()]


def check_label(label_path: Path, num_classes: int) -> tuple[list[str], Counter]:
    """Перевіряє label-файл і повертає список помилок та кількість об'єктів за класами."""
    problems: list[str] = []
    classes: Counter = Counter()
    for i, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append(f"{label_path.name}:{i}: очікується 5 значень, отримано {len(parts)}")
            continue
        cls = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        if not 0 <= cls < num_classes:
            problems.append(f"{label_path.name}:{i}: невідомий class_id {cls}")
        if any(c < 0 or c > 1 for c in coords):
            problems.append(f"{label_path.name}:{i}: координати поза межами [0, 1]: {coords}")
        classes[cls] += 1
    return problems, classes


def main() -> None:
    args = parse_args()
    source, dest = Path(args.source), Path(args.dest)
    rng = random.Random(args.seed)

    if not source.is_dir():
        sys.exit(f"[ПОМИЛКА] Вихідний датасет не знайдено: {source}")
    if dest.exists():
        if not args.overwrite:
            sys.exit(f"[ПОМИЛКА] Директорія {dest} уже існує. Для перестворення використовується --overwrite.")
        shutil.rmtree(dest)

    names = load_names(source)
    wanted = {"train": args.train, "val": args.val, "test": args.test}

    # Відбір зображень для кожної підмножини
    selected: dict[str, list[Path]] = {}
    train_pool = labeled_images(source, "train")
    val_pool = labeled_images(source, "val")
    test_pool = labeled_images(source, "test")

    rng.shuffle(train_pool)
    rng.shuffle(val_pool)
    selected["train"] = train_pool[: args.train]
    selected["val"] = val_pool[: args.val]
    if test_pool:
        rng.shuffle(test_pool)
        selected["test"] = test_pool[: args.test]
    else:
        print("[INFO] Підмножина test у джерелі відсутня. Test сформовано з val без перетину з вибіркою val.")
        selected["test"] = val_pool[args.val: args.val + args.test]

    all_problems: list[str] = []
    print(f"Джерело:     {source}\nПризначення: {dest}\nSeed:        {args.seed}\n")
    for split in SPLITS:
        imgs = selected[split]
        if len(imgs) < wanted[split]:
            print(f"[УВАГА] {split}: запитано {wanted[split]}, доступно {len(imgs)}")
        img_out = dest / "images" / split
        lbl_out = dest / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        split_classes: Counter = Counter()
        for img in imgs:
            label = img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt"
            shutil.copy2(img, img_out / img.name)
            shutil.copy2(label, lbl_out / label.name)
            problems, classes = check_label(label, len(names))
            all_problems += [f"{split}/{p}" for p in problems]
            split_classes += classes

        n_img = sum(1 for p in img_out.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        n_lbl = sum(1 for p in lbl_out.glob("*.txt"))
        print(f"{split:5s}: зображень={n_img:4d}  labels={n_lbl:4d}  об'єктів={sum(split_classes.values())}")
        print("       " + ", ".join(f"{names[c]}={n}" for c, n in sorted(split_classes.items())))

    data_yaml = {
        "path": dest.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    with open(dest / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)
    print(f"\nСтворено {dest / 'data.yaml'} (класів: {len(names)})")

    if all_problems:
        print(f"\n[УВАГА] Виявлено помилок у розмітці: {len(all_problems)}")
        for p in all_problems[:20]:
            print("  " + p)
    else:
        print("Перевірку розмітки виконано: помилок не виявлено.")


if __name__ == "__main__":
    main()
