"""CLI training entrypoint for VL-GTR."""

import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
from transformers import RobertaTokenizer

from vl_gtr.config import Config
from vl_gtr.data import (
    FlickrGroundingDataset,
    custom_collate_fn,
    parse_flickr_entities,
    split_samples_by_image,
)
from vl_gtr.engine import (
    configure_stage_1,
    configure_stage_2,
    evaluate,
    load_checkpoint,
    save_checkpoint,
    train_one_epoch,
)
from vl_gtr.losses import GroundingLoss, HungarianMatcher
from vl_gtr.metrics import export_metrics
from vl_gtr.model import VL_GTR
from vl_gtr.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VL-GTR on Flickr30k Entities.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    if args.dataset_root is not None:
        cfg.dataset_root = args.dataset_root
    if args.stage1_epochs is not None:
        cfg.stage1_epochs = args.stage1_epochs
    if args.stage2_epochs is not None:
        cfg.stage2_epochs = args.stage2_epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_samples is not None:
        cfg.num_samples_to_use = args.num_samples
    if args.output is not None:
        cfg.model_save_path = args.output
    if args.no_amp:
        cfg.use_amp = False
    if args.device is not None:
        cfg.device = args.device

    set_seed(cfg.seed)
    print(f"Using device: {cfg.device}")

    all_samples = parse_flickr_entities(
        cfg.annotations_dir, cfg.sentences_dir, cfg.image_dir, cfg.num_samples_to_use
    )
    train_samples, val_samples = split_samples_by_image(
        all_samples, train_split=cfg.train_split, seed=cfg.seed
    )

    tokenizer = RobertaTokenizer.from_pretrained(cfg.text_model_name)
    image_transform = T.Compose(
        [
            T.Resize((cfg.img_size, cfg.img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = FlickrGroundingDataset(
        train_samples,
        tokenizer,
        image_transform,
        max_text_len=cfg.max_text_len,
        is_train=True,
    )
    val_dataset = FlickrGroundingDataset(
        val_samples,
        tokenizer,
        image_transform,
        max_text_len=cfg.max_text_len,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=custom_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=custom_collate_fn,
    )

    model = VL_GTR(
        vision_model_name=cfg.vision_model_name,
        text_model_name=cfg.text_model_name,
        hidden_dim=cfg.hidden_dim,
        num_queries=cfg.num_queries,
        max_text_len=cfg.max_text_len,
    ).to(cfg.device)

    matcher = HungarianMatcher(
        cost_class=1.0,
        cost_bbox=cfg.bbox_loss_coef,
        cost_giou=cfg.giou_loss_coef,
    )
    loss_fn = GroundingLoss(matcher=matcher, eos_coef=cfg.eos_coef)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp and cfg.device.startswith("cuda"))

    start_stage = 1
    start_epoch = 0
    best_acc = 0.0
    history: list[dict] = []
    ckpt_data = None
    if args.resume:
        ckpt_data = load_checkpoint(args.resume, model, device=cfg.device)
        start_stage = ckpt_data.get("stage", 1)
        start_epoch = ckpt_data.get("epoch", 0) + 1
        best_acc = ckpt_data.get("best_acc", 0.0)
        print(f"Resumed from {args.resume} (stage={start_stage}, epoch={start_epoch})")

    stages = [
        (1, cfg.stage1_epochs, configure_stage_1),
        (2, cfg.stage2_epochs, configure_stage_2),
    ]
    for stage_num, num_epochs, setup_fn in stages:
        if stage_num < start_stage or num_epochs <= 0:
            continue
        print(f"\n=== Stage {stage_num} ===")
        optimizer = setup_fn(model, cfg)
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(num_epochs, 1)
        )
        epoch_begin = start_epoch if stage_num == start_stage else 0
        if ckpt_data is not None and stage_num == start_stage:
            if "optimizer" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer"])
            if "scheduler" in ckpt_data:
                lr_scheduler.load_state_dict(ckpt_data["scheduler"])
            if ckpt_data.get("scaler") is not None:
                scaler.load_state_dict(ckpt_data["scaler"])

        for epoch in range(epoch_begin, num_epochs):
            print(f"\n--- Stage {stage_num} | Epoch {epoch + 1}/{num_epochs} ---")
            avg_loss = train_one_epoch(
                model, train_loader, optimizer, loss_fn, cfg.device, cfg, scaler=scaler
            )
            metrics = evaluate(model, val_loader, cfg.device)
            lr_scheduler.step()

            acc_at_05 = metrics["acc@0.5"]
            print(
                f"Epoch {epoch + 1} | Train Loss: {avg_loss:.4f} | "
                f"Val IoU: {metrics['mean_iou']:.4f} | "
                f"Acc@0.25: {metrics['acc@0.25']:.4f} | "
                f"Acc@0.5: {acc_at_05:.4f} | "
                f"Acc@0.75: {metrics['acc@0.75']:.4f} | "
                f"Small Acc@0.5: {metrics['acc@0.5_small']:.4f}"
            )

            history.append({"stage": stage_num, "epoch": epoch + 1, "train_loss": avg_loss, **metrics})
            export_metrics(history)

            save_checkpoint(
                cfg.checkpoint_path,
                model,
                optimizer,
                lr_scheduler,
                scaler,
                stage=stage_num,
                epoch=epoch,
                best_acc=best_acc,
            )
            if acc_at_05 > best_acc:
                best_acc = acc_at_05
                torch.save(model.state_dict(), cfg.model_save_path)
                print(f"Saved new best model to {cfg.model_save_path}")


if __name__ == "__main__":
    main()
