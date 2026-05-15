"""
Собирает метрики всех экспериментов из runs/ в один Excel файл для сравнения.
Gracefully обрабатывает пропущенные поля и незавершённые эксперименты.
"""

from pathlib import Path
import yaml
import pandas as pd
from datetime import datetime


def load_yaml(filepath):
    """Безопасно загружает YAML файл."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"Ошибка при чтении {filepath}: {e}")
        return {}


def extract_metrics(metrics_dict, config_dict, run_dir_name):
    """Вытаскивает ключевые метрики из metrics.yaml и config.yaml."""
    
    row = {
        "run_dir": run_dir_name,
        "model": config_dict.get("model", {}).get("name", "N/A"),
        "pretrained": config_dict.get("model", {}).get("pretrained_backbone", "N/A"),
        "loss_name": config_dict.get("train", {}).get("loss_name", "N/A"),
        "batch_size": config_dict.get("train", {}).get("batch_size", "N/A"),
        "learning_rate": config_dict.get("train", {}).get("learning_rate", "N/A"),
        "pos_weight": config_dict.get("train", {}).get("pos_weight", None),
        "use_amp": config_dict.get("train", {}).get("use_amp", False),
        "amp_dtype": config_dict.get("train", {}).get("amp_dtype", "N/A"),
        "resize_mode": config_dict.get("data", {}).get("resize_mode", "N/A"),
        
        # Статус эксперимента
        "epochs_completed": metrics_dict.get("epochs_completed", "N/A"),
        "best_epoch": metrics_dict.get("best_epoch", "N/A"),
        
        # Лучшие метрики
        # "best_val_score": metrics_dict.get("best_val_score", "N/A"),
        
        # # Best на лучшей эпохе (train)
        # "best_train_loss": metrics_dict.get("best", {}).get("train", {}).get("loss", "N/A"),
        # "best_train_iou": metrics_dict.get("best", {}).get("train", {}).get("iou", "N/A"),
        # "best_train_dice": metrics_dict.get("best", {}).get("train", {}).get("dice", "N/A"),
        
        # # Best на лучшей эпохе (val)
        # "best_val_loss": metrics_dict.get("best", {}).get("val", {}).get("loss", "N/A"),
        # "best_val_iou": metrics_dict.get("best", {}).get("val", {}).get("iou", "N/A"),
        # "best_val_dice": metrics_dict.get("best", {}).get("val", {}).get("dice", "N/A"),
        
        # Test метрики
        "test_loss": metrics_dict.get("test", {}).get("loss", "N/A"),
        "test_iou": metrics_dict.get("test", {}).get("iou", "N/A"),
        "test_dice": metrics_dict.get("test", {}).get("dice", "N/A"),
        
        # Размеры данных
        "train_count": metrics_dict.get("counts", {}).get("train", "N/A"),
        "val_count": metrics_dict.get("counts", {}).get("val", "N/A"),
        "test_count": metrics_dict.get("counts", {}).get("test", "N/A"),
    }
    
    return row


def main():
    runs_root = Path("runs")
    
    if not runs_root.exists():
        print(f"Папка {runs_root} не найдена")
        return
    
    all_rows = []
    
    # Рекурсивно ищем все metrics.yaml
    for metrics_file in sorted(runs_root.rglob("metrics.yaml")):
        run_dir = metrics_file.parent
        config_file = run_dir / "config.yaml"
        
        run_dir_name = f"{run_dir.parent.name}/{run_dir.name}"
        
        metrics = load_yaml(metrics_file)
        config = load_yaml(config_file)
        
        row = extract_metrics(metrics, config, run_dir_name)
        all_rows.append(row)
    
    if not all_rows:
        print("Не найдено ни одного metrics.yaml в runs/")
        return
    
    # Создаём DataFrame
    df = pd.DataFrame(all_rows)
    
    # Сортируем по run_dir для удобства
    df = df.sort_values("run_dir").reset_index(drop=True)
    
    # Сохраняем в Excel
    output_file = f"experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    
    try:
        # Пытаемся использовать xlsxwriter (более надёжный на Windows)
        df.to_excel(output_file, sheet_name="Experiments", index=False, engine="xlsxwriter")
    except Exception as e1:
        print(f"xlsxwriter не подходит: {e1}")
        try:
            # Fallback на openpyxl
            df.to_excel(output_file, sheet_name="Experiments", index=False, engine="openpyxl")
        except Exception as e2:
            print(f"Ошибка при записи Excel: {e2}")
            # Последний fallback - сохраняем как CSV
            csv_file = output_file.replace(".xlsx", ".csv")
            df.to_csv(csv_file, index=False)
            print(f"✓ Экспортировано в CSV: {csv_file}")
            return
    
    print(f"✓ Данные экспортированы в: {output_file}")
    print(f"✓ Всего экспериментов: {len(df)}")
    
    # Краткая статистика
    print("\nКраткая статистика:")
    print(f"  Модели: {[m for m in df['model'].unique() if m != 'N/A']}")
    print(f"  Loss функции: {[l for l in df['loss_name'].unique() if l != 'N/A']}")
    
    # Batch sizes - безопасная сортировка
    batch_sizes = []
    for bs in df['batch_size'].unique():
        if bs != "N/A":
            try:
                batch_sizes.append(int(bs))
            except (ValueError, TypeError):
                pass
    print(f"  Batch sizes: {sorted(batch_sizes)}")
    
    # Топ 5 по best_val_dice
    numeric_cols = ["best_val_dice", "test_dice", "best_val_iou", "test_iou"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    
    if "best_val_dice" in df.columns and df["best_val_dice"].notna().any():
        print("\nТоп 5 по best_val_dice:")
        top5 = df.nlargest(5, "best_val_dice")[["run_dir", "model", "loss_name", "best_val_dice", "test_dice"]]
        for idx, row in top5.iterrows():
            print(f"  {row['run_dir']:40s} {row['model']:20s} {row['loss_name']:10s} val_dice={row['best_val_dice']:.4f} test_dice={row['test_dice']:.4f}")


if __name__ == "__main__":
    main()
