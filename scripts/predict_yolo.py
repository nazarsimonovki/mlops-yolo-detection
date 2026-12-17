#!/usr/bin/env python3
"""Прогнозування навченою YOLO-моделлю на тестових зображеннях.

Запуск з кореневої директорії репозиторію:
    python scripts/predict_yolo.py \
        --model runs/lab03_script/yolo11n_construction_ppe_small/weights/best.pt \
        --source datasets/construction-ppe-small/images/test \
        --conf 0.25 --project runs/lab03_prediction --name predictions_best_model

Скрипт виконує такі дії:
  * перевіряє наявність файлу моделі та джерела зображень;
  * виконує прогнозування і зберігає зображення з bounding boxes;
  * зберігає зведення predictions_summary.json (кількість виявлених об'єктів за класами).

Відносний шлях --project перетворюється на абсолютний (див. train_yolo.py), каталог
прогнозування перезаписується (exist_ok=True), щоб шлях до результатів був сталим.
"""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Прогнозування навченою YOLO-моделлю")
    parser.add_argument("--model", required=True, help="шлях до навченої моделі (best.pt)")
    parser.add_argument("--source", default="datasets/construction-ppe-small/images/test",
                        help="зображення, каталог зображень або відео")
    parser.add_argument("--conf", type=float, default=0.25, help="поріг впевненості")
    parser.add_argument("--imgsz", type=int, default=416, help="розмір вхідного зображення")
    parser.add_argument("--device", default="cpu", help="пристрій: cpu або індекс GPU")
    parser.add_argument("--project", default="runs/lab03_prediction", help="каталог результатів прогнозування")
    parser.add_argument("--name", default="predictions_best_model", help="назва запуску прогнозування")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    source_path = Path(args.source)

    if not model_path.exists():
        sys.exit(f"[ПОМИЛКА] Файл моделі не знайдено: {model_path}")
    if not source_path.exists():
        sys.exit(f"[ПОМИЛКА] Джерело для прогнозування не знайдено: {source_path}")

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    results = model.predict(
        source=str(source_path),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        save=True,
        stream=True,
        verbose=False,
    )

    class_counter: Counter[str] = Counter()
    per_image = {}
    for result in results:
        names = [result.names[int(c)] for c in result.boxes.cls.tolist()]
        class_counter.update(names)
        per_image[Path(result.path).name] = len(names)

    prediction_dir = Path(model.predictor.save_dir)
    summary = {
        "model": str(model_path),
        "source": str(source_path),
        "conf": args.conf,
        "imgsz": args.imgsz,
        "images": len(per_image),
        "detections_total": sum(class_counter.values()),
        "detections_by_class": dict(class_counter.most_common()),
        "detections_per_image": per_image,
    }
    summary_path = prediction_dir / "predictions_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("Прогнозування завершено")
    print(f"Оброблено зображень: {summary['images']}")
    print(f"Виявлено об'єктів:   {summary['detections_total']}")
    print("За класами:          " + ", ".join(f"{k}={v}" for k, v in class_counter.most_common()))
    print(f"Результати:          {prediction_dir}")
    print(f"Зведення:            {summary_path}")


if __name__ == "__main__":
    main()
