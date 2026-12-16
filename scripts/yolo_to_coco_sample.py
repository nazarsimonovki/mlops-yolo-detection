#!/usr/bin/env python3
"""Формування COCO JSON з підмножини YOLO-датасету (для перевірки convert_coco()).

Запуск з кореневої директорії репозиторію:
    python scripts/yolo_to_coco_sample.py --split val --out datasets/coco_sample

Результат:
    datasets/coco_sample/images/<split>/*.jpg
    datasets/coco_sample/annotations/<split>.json   (розділи images / annotations / categories)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертація підмножини YOLO-датасету в COCO JSON")
    parser.add_argument("--dataset", default="datasets/construction-ppe-small", help="коренева директорія YOLO-датасету")
    parser.add_argument("--split", default="val", help="підмножина для конвертації")
    parser.add_argument("--out", default="datasets/coco_sample", help="директорія результату")
    args = parser.parse_args()

    root, out = Path(args.dataset), Path(args.out)
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))

    img_out = out / "images" / args.split
    ann_out = out / "annotations"
    img_out.mkdir(parents=True, exist_ok=True)
    ann_out.mkdir(parents=True, exist_ok=True)

    # У COCO category_id нумерується з 1, у YOLO class_id нумерується з 0
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": int(k) + 1, "name": v} for k, v in names.items()],
    }
    ann_id = 1
    images = sorted((root / "images" / args.split).glob("*.*"))
    for img_id, img_path in enumerate(images, start=1):
        width, height = Image.open(img_path).size
        shutil.copy2(img_path, img_out / img_path.name)
        coco["images"].append({"id": img_id, "file_name": img_path.name, "width": width, "height": height})

        label_path = root / "labels" / args.split / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = int(float(parts[0]))
            xc, yc, w, h = (float(v) for v in parts[1:])
            # YOLO (нормалізований центр) -> COCO (лівий верхній кут, ширина, висота в пікселях)
            bw, bh = w * width, h * height
            x_min, y_min = xc * width - bw / 2, yc * height - bh / 2
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls + 1,
                "bbox": [round(x_min, 2), round(y_min, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    json_path = ann_out / f"{args.split}.json"
    json_path.write_text(json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Зображень: {len(coco['images'])}, анотацій: {len(coco['annotations'])}, "
          f"категорій: {len(coco['categories'])}")
    print(f"Збережено: {json_path}")


if __name__ == "__main__":
    main()
