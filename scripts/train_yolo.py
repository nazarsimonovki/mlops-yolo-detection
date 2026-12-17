#!/usr/bin/env python3
"""Автоматизоване навчання YOLO-моделі на датасеті construction-ppe-small.

Запуск з кореневої директорії репозиторію:
    python scripts/train_yolo.py --epochs 10 --imgsz 416 --batch 1 --device cpu \
        --name yolo11n_construction_ppe_small

Скрипт виконує такі дії:
  * приймає параметри навчання через аргументи командного рядка;
  * перевіряє наявність data.yaml;
  * формує назву експерименту з часовою міткою, якщо --name не задано;
  * запускає навчання Ultralytics YOLO;
  * зберігає run_metadata.json (параметри запуску, версії ПЗ, Git-коміт, хеш датасету DVC)
    у каталог експерименту.

Відносний шлях --project перетворюється на абсолютний, оскільки Ultralytics 8.4
розміщує відносний project усередині runs/detect/ (runs/detect/runs/lab03_script/...).
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

import yaml


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Автоматизоване навчання YOLO на датасеті construction-ppe-small")
    parser.add_argument("--model", default="yolo11n.pt", help="базова модель YOLO або шлях до ваг")
    parser.add_argument("--data", default="datasets/construction-ppe-small/data.yaml", help="шлях до data.yaml")
    parser.add_argument("--epochs", type=int, default=10, help="кількість епох")
    parser.add_argument("--imgsz", type=int, default=416, help="розмір вхідного зображення")
    parser.add_argument("--batch", type=int, default=1, help="розмір batch")
    parser.add_argument("--device", default="cpu", help="пристрій: cpu або індекс GPU, наприклад 0")
    parser.add_argument("--workers", type=int, default=0, help="кількість процесів завантаження даних")
    parser.add_argument("--patience", type=int, default=10, help="кількість епох без покращення для early stopping")
    parser.add_argument("--seed", type=int, default=42, help="seed для відтворюваності")
    parser.add_argument("--project", default="runs/lab03_script", help="каталог результатів експериментів")
    parser.add_argument("--name", default=None, help="назва експерименту; без значення формується з часовою міткою")
    parser.add_argument("--exist-ok", action="store_true", help="перезаписати наявний каталог експерименту")
    return parser.parse_args()


def create_experiment_name(model_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{Path(model_name).stem}_construction_ppe_{timestamp}"


def run_command(command: list[str]) -> str | None:
    """Повертає вивід команди або None, якщо команда недоступна."""
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dataset_dvc_hash(data_path: Path) -> str | None:
    """Повертає md5 версії датасету з відповідного .dvc-файлу (datasets/<name>.dvc)."""
    dvc_file = data_path.parent.with_suffix(".dvc")
    if not dvc_file.exists():
        return None
    with dvc_file.open(encoding="utf-8") as file:
        content = yaml.safe_load(file)
    outs = content.get("outs", [])
    return outs[0].get("md5") if outs else None


def save_run_metadata(run_dir: Path, args: Namespace, data_path: Path) -> Path:
    import torch
    import ultralytics

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "git_commit": run_command(["git", "rev-parse", "--short", "HEAD"]),
        "dataset_dvc_md5": dataset_dvc_hash(data_path),
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "patience": args.patience,
        "seed": args.seed,
        "project": args.project,
        "name": args.name,
        "run_dir": str(run_dir),
        "best_model_path": str(run_dir / "weights" / "best.pt"),
        "last_model_path": str(run_dir / "weights" / "last.pt"),
    }
    output_path = run_dir / "run_metadata.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)
    return output_path


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        sys.exit(f"[ПОМИЛКА] Файл конфігурації датасету не знайдено: {data_path}")

    if args.name is None:
        args.name = create_experiment_name(args.model)
    project_dir = Path(args.project).resolve()

    print("Запуск навчання YOLO")
    print(f"Модель:            {args.model}")
    print(f"Датасет:           {args.data}")
    print(f"Епохи:             {args.epochs}")
    print(f"Розмір зображення: {args.imgsz}")
    print(f"Batch:             {args.batch}")
    print(f"Пристрій:          {args.device}")
    print(f"Експеримент:       {project_dir / args.name}")
    print()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        project=str(project_dir),
        name=args.name,
        exist_ok=args.exist_ok,
    )

    run_dir = Path(model.trainer.save_dir)
    metadata_path = save_run_metadata(run_dir, args, data_path)

    print()
    print("Навчання завершено")
    print(f"Каталог експерименту: {run_dir}")
    print(f"Найкраща модель:      {run_dir / 'weights' / 'best.pt'}")
    print(f"Остання модель:       {run_dir / 'weights' / 'last.pt'}")
    print(f"Метадані запуску:     {metadata_path}")


if __name__ == "__main__":
    main()
