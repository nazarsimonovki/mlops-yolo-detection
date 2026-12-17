#!/usr/bin/env python3
"""Аналіз метрик навчання YOLO на основі файлу results.csv.

Запуск з кореневої директорії репозиторію:
    python scripts/analyze_metrics.py \
        --results runs/lab03_script/yolo11n_construction_ppe_small/results.csv \
        --output-dir artifacts/lab03/metrics

Скрипт виконує такі дії:
  * зчитує results.csv і нормалізує назви колонок;
  * визначає найкращу епоху за метрикою mAP50-95;
  * зберігає підсумкові метрики найкращої та останньої епох у metrics_summary.json і metrics_summary.csv;
  * будує графіки precision/recall, mAP50/mAP50-95 і функцій втрат (box_loss, cls_loss, dfl_loss).
"""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # побудова графіків без графічного інтерфейсу (сервер без дисплея)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Колонки results.csv в Ultralytics 8.x: metrics/precision(B), metrics/recall(B),
# metrics/mAP50(B), metrics/mAP50-95(B); суфікс (B) означає bounding box.
METRIC_PATTERNS = {
    "precision": "metrics/precision",
    "recall": "metrics/recall",
    "mAP50": "metrics/map50(",
    "mAP50_95": "metrics/map50-95",
}
LOSS_NAMES = ("box_loss", "cls_loss", "dfl_loss")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Аналіз метрик навчання YOLO з results.csv")
    parser.add_argument("--results", required=True, help="шлях до results.csv")
    parser.add_argument("--output-dir", default="artifacts/lab03/metrics", help="каталог для підсумків і графіків")
    return parser.parse_args()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [column.strip() for column in df.columns]
    return df


def find_column(df: pd.DataFrame, pattern: str) -> str:
    for column in df.columns:
        if column.lower().startswith(pattern.lower()):
            return column
    raise KeyError(f"Колонку '{pattern}' не знайдено. Наявні колонки: {list(df.columns)}")


def build_metric_summary(df: pd.DataFrame) -> dict:
    epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]
    columns = {key: find_column(df, pattern) for key, pattern in METRIC_PATTERNS.items()}

    best_row = df.loc[df[columns["mAP50_95"]].idxmax()]
    last_row = df.iloc[-1]

    def metrics_of(row: pd.Series) -> dict:
        return {key: round(float(row[column]), 5) for key, column in columns.items()}

    return {
        "epochs_total": int(len(df)),
        "best_epoch_by_map50_95": int(best_row[epoch_col]),
        "last_epoch": int(last_row[epoch_col]),
        "best_metrics": metrics_of(best_row),
        "last_epoch_metrics": metrics_of(last_row),
        "columns": {"epoch": epoch_col, **columns},
    }


def save_summary(summary: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "metrics_summary.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    rows = [
        {"stage": "best_epoch_by_mAP50_95", "epoch": summary["best_epoch_by_map50_95"], **summary["best_metrics"]},
        {"stage": "last_epoch", "epoch": summary["last_epoch"], **summary["last_epoch_metrics"]},
    ]
    csv_path = output_dir / "metrics_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"Збережено підсумкові метрики: {json_path}")
    print(f"Збережено таблицю метрик:     {csv_path}")


def plot_lines(df: pd.DataFrame, x_col: str, series: dict[str, str], title: str, path: Path,
               best_epoch: int | None = None) -> None:
    plt.figure(figsize=(7, 4.5))
    for label, column in series.items():
        plt.plot(df[x_col], df[column], marker="o", markersize=3, label=label)
    if best_epoch is not None:
        plt.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"best epoch = {best_epoch}")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_main_metrics(df: pd.DataFrame, summary: dict, output_dir: Path) -> None:
    cols = summary["columns"]
    epoch_col = cols["epoch"]
    best_epoch = summary["best_epoch_by_map50_95"]

    plot_lines(df, epoch_col, {"precision": cols["precision"], "recall": cols["recall"]},
               "Precision and Recall during training", output_dir / "precision_recall_plot.png", best_epoch)
    plot_lines(df, epoch_col, {"mAP50": cols["mAP50"], "mAP50-95": cols["mAP50_95"]},
               "mAP metrics during training", output_dir / "map_plot.png", best_epoch)

    loss_series = {}
    for split in ("train", "val"):
        for loss in LOSS_NAMES:
            column = f"{split}/{loss}"
            if column in df.columns:
                loss_series[column] = column
    if loss_series:
        plot_lines(df, epoch_col, loss_series, "Losses during training", output_dir / "loss_plot.png")

    print(f"Збережено графіки:            {output_dir}")


def main() -> None:
    args = parse_args()
    results_path = Path(args.results)
    output_dir = Path(args.output_dir)

    if not results_path.exists():
        sys.exit(f"[ПОМИЛКА] Файл results.csv не знайдено: {results_path}")

    df = normalize_columns(pd.read_csv(results_path))
    summary = build_metric_summary(df)

    save_summary(summary, output_dir)
    plot_main_metrics(df, summary, output_dir)

    best = summary["best_metrics"]
    print()
    print("Аналіз метрик завершено")
    print(f"Епох виконано:  {summary['epochs_total']}")
    print(f"Найкраща епоха: {summary['best_epoch_by_map50_95']} "
          f"(mAP50-95={best['mAP50_95']:.4f}, mAP50={best['mAP50']:.4f}, "
          f"P={best['precision']:.4f}, R={best['recall']:.4f})")
    print()
    print(json.dumps(summary, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
