from pathlib import Path
import shutil

import torch
import torch.optim as optim
import yaml

from segmentation.config import make_run_dir, read_config, resolve_device, set_seed
from segmentation.data import (
    build_pairs,
    copy_split_data,
    create_loaders,
    prepare_split_dirs,
    split_pairs,
    split_pairs_stratified,
)
from segmentation.model import build_segmentation_model
from segmentation.training import build_loss, run_epoch
from segmentation.visualization import save_loss_plot, visualize_test_samples


def write_metrics(metrics_path, metrics):
    with open(metrics_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(metrics, file, sort_keys=False)


def main():
    config_path = Path("config.yaml")
    config = read_config(config_path)

    seed = config["project"]["seed"]
    set_seed(seed)

    device = resolve_device(config["project"]["device"])
    print(f"Pouzite zariadenie: {device}")

    images_dir = config["paths"]["images_dir"]
    masks_dir = config["paths"]["masks_dir"]
    output_root = Path(config["paths"]["output_root"])

    suffix = config["mask"]["suffix"]
    threshold = config["mask"]["threshold"]

    image_size = config["data"]["image_size"]
    resize_mode = str(config["data"].get("resize_mode", "square")).lower().strip()
    target_height = config["data"].get("target_height")
    target_width = config["data"].get("target_width")
    target_size = None
    if resize_mode == "custom":
        if target_height is None or target_width is None:
            raise ValueError("Pre data.resize_mode='custom' nastav data.target_height a data.target_width")
        target_size = (int(target_height), int(target_width))
    num_workers = config["data"]["num_workers"]
    pin_memory = config["data"]["pin_memory"]

    train_ratio = config["data"]["split"]["train"]
    val_ratio = config["data"]["split"]["val"]
    test_ratio = config["data"]["split"]["test"]
    stratify_cfg = config["data"].get("stratify", {})
    stratify_enabled = stratify_cfg.get("enabled", False)
    stratify_bins = stratify_cfg.get("bins", 8)

    epochs = config["train"]["epochs"]
    batch_size = config["train"]["batch_size"]
    learning_rate = config["train"]["learning_rate"]
    weight_decay = config["train"]["weight_decay"]
    patience = config["train"]["early_stopping_patience"]
    min_delta = config["train"]["min_delta"]
    early_stopping_metric = str(config["train"].get("early_stopping_metric", "iou")).lower().strip()
    if early_stopping_metric not in {"iou", "dice"}:
        raise ValueError("train.early_stopping_metric musi byt 'iou' alebo 'dice'")
    save_test_samples = bool(config["train"].get("save_test_samples", False))
    loss_name = config["train"].get("loss_name", "bce")
    bce_weight = config["train"].get("bce_weight", 0.5)
    dice_weight = config["train"].get("dice_weight", 0.5)
    pos_weight = config["train"].get("pos_weight", None)
    use_amp = bool(config["train"].get("use_amp", False))
    amp_dtype_str = str(config["train"].get("amp_dtype", "fp16")).lower()
    if amp_dtype_str in {"bf16", "bfloat16"}:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    model_name = config["model"]["name"]
    pretrained_backbone = config["model"]["pretrained_backbone"]
    num_classes = config["model"]["num_classes"]

    run_dir = make_run_dir(output_root, model_name)
    run_config_path = run_dir / "config.yaml"
    shutil.copy2(config_path, run_config_path)
    print(f"Ulozena konfiguracia: {run_config_path}")

    pairs, missing_masks = build_pairs(images_dir, masks_dir, suffix)

    if len(pairs) == 0:
        raise RuntimeError("Nenasli sa ziadne pary obrazok a maska")

    if len(missing_masks) > 0:
        missing_file = run_dir / "missing_masks.txt"
        with open(missing_file, "w", encoding="utf-8") as file:
            for name in missing_masks:
                file.write(name + "\n")
        print(f"Pozor, chybajuce masky: {len(missing_masks)}")

    if stratify_enabled:
        train_pairs, val_pairs, test_pairs = split_pairs_stratified(
            pairs=pairs,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            num_bins=stratify_bins,
        )
        print(f"Pouzity stratifikovany split (bins={stratify_bins})")
    else:
        train_pairs, val_pairs, test_pairs = split_pairs(pairs, train_ratio, val_ratio, test_ratio, seed)

    print(f"Pocet train: {len(train_pairs)}")
    print(f"Pocet val: {len(val_pairs)}")
    print(f"Pocet test: {len(test_pairs)}")
    print(f"Resize mode: {resize_mode}")
    if target_size is not None:
        print(f"Custom target size: {target_size[0]}x{target_size[1]}")

    save_split_data = bool(config["train"].get("save_split_data", False))
    if save_split_data:
        split_root = prepare_split_dirs(run_dir)
        copy_split_data(split_root, "train", train_pairs)
        copy_split_data(split_root, "val", val_pairs)
        copy_split_data(split_root, "test", test_pairs)
    else:
        print("Ukladanie splitov vypnute (save_split_data=false)")

    train_loader, val_loader, test_loader = create_loaders(
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        resize_mode=resize_mode,
        target_size=target_size,
    )

    model = build_segmentation_model(
        model_name=model_name,
        pretrained_backbone=pretrained_backbone,
        num_classes=num_classes,
    )
    model = model.to(device)
    criterion = build_loss(loss_name=loss_name, bce_weight=bce_weight, dice_weight=dice_weight, pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    print(f"Pouzity loss: {loss_name}")
    print(f"Early stopping metric: {early_stopping_metric}")

    scaler = None
    if use_amp and getattr(device, "type", "cpu").startswith("cuda") and torch.cuda.is_available():
        scaler = torch.amp.GradScaler("cuda")
        print(f"AMP enabled with dtype={amp_dtype_str}")
    else:
        if use_amp:
            print("AMP requested but CUDA not available; running without AMP")

    history_train_loss = []
    history_val_loss = []

    best_val_score = float("-inf")
    wait = 0
    best_model_path = run_dir / "best_model.pt"
    best_epoch = 0
    best_epoch_metrics = {
        "train": {},
        "val": {},
    }

    metrics_path = run_dir / "metrics.yaml"

    def build_metrics_payload(current_epoch, test_metrics=None):
        payload = {
            "epochs_requested": epochs,
            "epochs_completed": current_epoch,
            "best_epoch": best_epoch,
            "early_stopping_metric": early_stopping_metric,
            "best_val_score": float(best_val_score),
            "best": {
                "train": best_epoch_metrics.get("train", {}),
                "val": best_epoch_metrics.get("val", {}),
            },
            "counts": {
                "train": len(train_pairs),
                "val": len(val_pairs),
                "test": len(test_pairs),
            },
        }
        if test_metrics is not None:
            payload["test"] = test_metrics
        return payload

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")

        train_loss, train_iou, train_dice, train_acc = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            threshold=threshold,
            train_mode=True,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )

        val_loss, val_iou, val_dice, val_acc = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            threshold=threshold,
            train_mode=False,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )

        history_train_loss.append(train_loss)
        history_val_loss.append(val_loss)

        print(f"train loss: {train_loss:.4f} iou: {train_iou:.4f} dice: {train_dice:.4f} acc: {train_acc:.4f}")
        print(f"val   loss: {val_loss:.4f} iou: {val_iou:.4f} dice: {val_dice:.4f} acc: {val_acc:.4f}")

        current_val_score = val_dice if early_stopping_metric == "dice" else val_iou

        if current_val_score > (best_val_score + min_delta):
            best_val_score = current_val_score
            wait = 0
            best_epoch = epoch
            best_epoch_metrics = {
                "train": {
                    "loss": float(train_loss),
                    "iou": float(train_iou),
                    "dice": float(train_dice),
                    "pixel_acc": float(train_acc),
                },
                "val": {
                    "loss": float(val_loss),
                    "iou": float(val_iou),
                    "dice": float(val_dice),
                    "pixel_acc": float(val_acc),
                },
            }
            torch.save(model.state_dict(), best_model_path)
            print("Ulozeny novy najlepsi model")
            write_metrics(metrics_path, build_metrics_payload(epoch))
            if save_test_samples:
                visualize_test_samples(model, device, threshold, run_dir, test_pairs, image_size, num_samples=50)
        else:
            wait += 1
            print(f"Bez zlepsenia: {wait}/{patience}")

        if wait >= patience:
            print("Early stopping aktivovany")
            break

    loss_plot_path = run_dir / "loss_curve.png"
    save_loss_plot(history_train_loss, history_val_loss, loss_plot_path)
    print(f"Ulozeny graf loss: {loss_plot_path}")

    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))

    test_loss, test_iou, test_dice, test_acc = run_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        threshold=threshold,
        train_mode=False,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        scaler=scaler,
    )

    print(f"test loss: {test_loss:.4f} iou: {test_iou:.4f} dice: {test_dice:.4f} acc: {test_acc:.4f}")

    if save_test_samples:
        visualize_test_samples(model, device, threshold, run_dir, test_pairs, image_size, num_samples=50)
        print(f"Ulozene test samples: {run_dir / 'test_samples'}")

    test_metrics = {
        "loss": float(test_loss),
        "iou": float(test_iou),
        "dice": float(test_dice),
        "pixel_acc": float(test_acc),
    }
    write_metrics(metrics_path, build_metrics_payload(epoch, test_metrics=test_metrics))

    print(f"Ulozene metriky: {metrics_path}")


if __name__ == "__main__":
    main()