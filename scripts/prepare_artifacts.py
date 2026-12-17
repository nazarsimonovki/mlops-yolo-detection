#!/usr/bin/env python3
"""Підготовка артефактів навчання YOLO для версіонування в DVC.

Запуск з кореневої директорії репозиторію:
    python scripts/prepare_artifacts.py \
        --run-dir runs/lab03_script/yolo11n_construction_ppe_small \
        --prediction-dir runs/lab03_prediction/predictions_best_model \
        --output-dir artifacts/lab03 --max-predictions 5

Структура результату:
    artifacts/lab03/
        model/        best.pt, last.pt
        metrics/      results.csv (+ metrics_summary.*, *_plot.png зі скрипта analyze_metrics.py)
        plots/        results.png, confusion_matrix.png, confusion_matrix_normalized.png, PR/F1-криві
        predictions/  приклади прогнозування, predictions_summary.json
        metadata/     args.yaml, run_metadata.json

Перед копіюванням прикладів прогнозування каталог predictions/ очищується, щоб у ньому
не залишалися файли з попередніх запусків.
"""

from __future__ import annotations

import shutil
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PLOT_FILES = (
    "results.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "BoxPR_curve.png",
    "BoxF1_curve.png",
)


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Підготовка артефактів навчання YOLO для DVC")
    parser.add_argument("--run-dir", required=True, help="каталог експерименту навчання YOLO")
    parser.add_argument("--prediction-dir", required=True, help="каталог результатів прогнозування")
    parser.add_argument("--output-dir", default="artifacts/lab03", help="каталог підготовлених артефактів")
    parser.add_argument("--max-predictions", type=int, default=5, help="кількість прикладів прогнозування")
    return parser.parse_args()


def copy_file(src: Path, dst: Path) -> bool:
    if not src.exists():
        print(f"[ПРОПУЩЕНО] Файл відсутній: {src}")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Скопійовано: {src} -> {dst}")
    return True


def copy_prediction_examples(prediction_dir: Path, output_dir: Path, max_predictions: int) -> int:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    images = sorted(p for p in prediction_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    selected = images[:max_predictions]
    for image_path in selected:
        copy_file(image_path, output_dir / image_path.name)
    copy_file(prediction_dir / "predictions_summary.json", output_dir / "predictions_summary.json")
    return len(selected)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    prediction_dir = Path(args.prediction_dir)
    output_dir = Path(args.output_dir)

    if not run_dir.exists():
        sys.exit(f"[ПОМИЛКА] Каталог експерименту не знайдено: {run_dir}")
    if not prediction_dir.exists():
        sys.exit(f"[ПОМИЛКА] Каталог прогнозування не знайдено: {prediction_dir}")
    if not (run_dir / "weights" / "best.pt").exists():
        sys.exit(f"[ПОМИЛКА] Файл ваг best.pt не знайдено у {run_dir / 'weights'}")

    model_dir = output_dir / "model"
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    metadata_dir = output_dir / "metadata"

    copy_file(run_dir / "weights" / "best.pt", model_dir / "best.pt")
    copy_file(run_dir / "weights" / "last.pt", model_dir / "last.pt")
    copy_file(run_dir / "results.csv", metrics_dir / "results.csv")
    for plot_name in PLOT_FILES:
        copy_file(run_dir / plot_name, plots_dir / plot_name)
    copy_file(run_dir / "args.yaml", metadata_dir / "args.yaml")
    copy_file(run_dir / "run_metadata.json", metadata_dir / "run_metadata.json")

    copied = copy_prediction_examples(prediction_dir, output_dir / "predictions", args.max_predictions)

    print()
    print("Підготовку артефактів завершено")
    print(f"Скопійовано прикладів прогнозування: {copied}")
    print(f"Каталог артефактів: {output_dir}")
    for sub_dir in sorted(p for p in output_dir.iterdir() if p.is_dir()):
        files = sorted(f.name for f in sub_dir.iterdir() if f.is_file())
        print(f"  {sub_dir.name}/: {', '.join(files) if files else '(порожньо)'}")


if __name__ == "__main__":
    main()
