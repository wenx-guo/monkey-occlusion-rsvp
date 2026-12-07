import os
from pathlib import Path
import argparse
from datetime import datetime
import torch

torch.set_float32_matmul_precision("high")
from dnn import NETWORK_TYPES
from dnn.dataset import ClutterDataModule, ClutterDataset
from dnn.model_architecture_bu import (
    RecurrentNetBU,
    RecurrentNetMultiLabel,
)
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    TQDMProgressBar,
)

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]

    str2bool = lambda v: v.lower() in ("yes", "true", "t", "1")
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Train a BLT model on the clutter dataset"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=ROOT / "occlusion_dataset",
        help="Existing dataset directory",
    )
    parser.add_argument(
        "--save_root_dir",
        type=Path,
        default=ROOT / "model_checkpoints",
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--network_type",
        type=str,
        default="BLT",
        choices=NETWORK_TYPES,
        help="Type of the recurrent network architecture",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        default="focal_bce",
        choices=["bce", "focal_bce"],
    )
    parser.add_argument(
        "--pos_weight",
        type=str2bool,
        default=False,
        help="Use positive weight for (focal) BCE loss",
    )
    parser.add_argument(
        "--w_mode",
        type=str,
        default="big_weight_on_last_T",
        choices=["linear", "average", "exp", "big_weight_on_last_T"],
        help="Weighting mode for timesteps",
    )
    parser.add_argument("--img_size", type=int, default=96)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_epochs", type=int, default=120)
    parser.add_argument(
        "--limit_train_batches",
        type=int,
        help="Maximum training batches per epoch for a short run",
    )
    parser.add_argument(
        "--limit_val_batches",
        type=int,
        help="Maximum validation batches for a short run",
    )
    parser.add_argument(
        "--limit_test_batches", type=int, help="Maximum test batches for a short run"
    )
    parser.add_argument("--num_timesteps", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--kernel_size", type=int, default=5)
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine_with_warm_restarts",
        choices=[
            "cosine_per_batch",
            "cosine_per_epoch",
            "cosine_with_warm_restarts",
            "one_cycle",
        ],
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    save_root_dir = args.save_root_dir
    biological_unrolling = True
    img_size = args.img_size
    network_type = args.network_type
    batch_size = args.batch_size
    max_epochs = args.max_epochs
    loss_type = args.loss_type
    pos_weight = args.pos_weight
    w_mode = args.w_mode
    lr = args.lr
    lr_scheduler = args.lr_scheduler
    seed = args.seed
    num_timesteps = args.num_timesteps
    kernel_size = args.kernel_size

    pl.seed_everything(seed, workers=True)

    # initialize dataset and datamodule
    dataset = ClutterDataset(root=dataset_dir, split="train", img_size=img_size)
    num_classes = int(dataset.num_classes)
    print(f"Number of classes: {num_classes}, {type(num_classes)}")
    dm = ClutterDataModule(
        root=dataset_dir,
        batch_size=batch_size,
        img_size=img_size,
        num_workers=args.num_workers,
    )

    # Initialize the selected recurrent architecture.
    net = RecurrentNetBU(
        network_type=network_type,
        conv_kernel_size=kernel_size,
        num_classes=num_classes,
        num_timesteps=num_timesteps,
    )
    model = RecurrentNetMultiLabel(
        recurrent_net=net,
        num_classes=num_classes,
        biological_unrolling=biological_unrolling,
        num_pos_classes=2,
        lr=lr,
        loss_type=loss_type,
        gamma=2.0,  # for focal loss
        pos_weight=pos_weight,
        w_mode=w_mode,
        max_epochs=max_epochs,
        lr_scheduler=lr_scheduler,
        prob_threshold=0.5,
    )

    # set up directories for saving models and logs
    save_dir = f"seed_{seed}_timestep_{num_timesteps}_mode_{w_mode}_lr_{lr}_scheduler_{lr_scheduler}_loss_{loss_type}_iters_{max_epochs}"
    if pos_weight:
        save_dir += "_pos_weight"
    save_dir += f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    net_str = network_type + str(kernel_size)
    save_dir = ROOT / "output/dnn/training" / net_str / save_dir
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    log_dir = os.path.join(save_dir, "logs")
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    tb_logger = TensorBoardLogger(save_dir=log_dir, name="tb")
    csv_logger = CSVLogger(save_dir=log_dir, name="csv")
    ckpt_cb = ModelCheckpoint(
        dirpath=save_root_dir,
        filename=net_str + "_{epoch:02d}-{val_top5_both:.4f}",
        save_top_k=1,
        monitor="val_top5_both",
        mode="max",
        save_last=True,
    )
    ckpt_cb.CHECKPOINT_NAME_LAST = net_str + "_last"
    lr_cb = LearningRateMonitor(logging_interval="epoch")

    progress_bar = TQDMProgressBar(refresh_rate=100)
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices="auto",
        logger=[tb_logger, csv_logger],
        callbacks=[ckpt_cb, lr_cb, progress_bar],
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        log_every_n_steps=10,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        limit_test_batches=args.limit_test_batches,
    )

    trainer.fit(model, datamodule=dm)
