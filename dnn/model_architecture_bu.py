from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torchmetrics.classification import MultilabelF1Score
import lightning.pytorch as pl
from torch.optim.lr_scheduler import (
    CosineAnnealingWarmRestarts,
    CosineAnnealingLR,
    OneCycleLR,
)
from utils import timestep_weights
from dnn import NETWORK_TYPES


def conv_layer_same(in_channels, out_channels, kernel_size=5, bias=True, use_wn=True):
    """weight normalization assists learning"""
    assert kernel_size % 2 == 1
    conv = nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=kernel_size // 2,
        bias=bias,
    )
    return weight_norm(conv) if use_wn else conv


class RecurrentLayerBU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        next_channels: Optional[int],
        kernel_size: int,
        lateral_on: bool = False,
        top_down_on: bool = False,
        ramp_up: bool = False,
        use_wn: bool = True,
    ):
        super().__init__()
        self.lateral_on = lateral_on
        self.top_down_on = top_down_on and (next_channels is not None)
        self.ramp_up = ramp_up

        self.bottom_up = conv_layer_same(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            bias=False,
            use_wn=use_wn,
        )
        if self.lateral_on:
            assert not ramp_up, "lateral and ramp_up cannot be both on."
            self.lateral = conv_layer_same(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                bias=False,
                use_wn=use_wn,
            )
        elif self.ramp_up:
            self.w_n = nn.Parameter(torch.tensor(0.1))

        if self.top_down_on:
            self.top_down = conv_layer_same(
                in_channels=next_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                bias=False,
                use_wn=use_wn,
            )

        self.bias = nn.Parameter(torch.zeros(out_channels, 1, 1))

        # hooks for pre_relu and relu outputs
        self.pre_relu = nn.Identity()
        self.relu = nn.ReLU(inplace=False)

    def forward(
        self,
        bu_prev: torch.Tensor,
        lateral_prev: Optional[torch.Tensor],
        td_prev: Optional[torch.Tensor],
    ):
        z = self.bottom_up(bu_prev)

        if self.lateral_on and lateral_prev is not None:
            z = z + self.lateral(lateral_prev)
        elif self.ramp_up and lateral_prev is not None:
            z = z + F.relu(self.w_n) * lateral_prev  # make the scalar non-negative

        if td_prev is not None:
            if self.top_down_on:
                td = self.top_down(td_prev)
                # nearest neighbor upsampling by factor of 2
                td = F.interpolate(
                    td, size=z.shape[-2:], mode="nearest"
                )  # size: output spatial size
                z = z + td
            else:
                # the last conv layer receiving top-down from readout
                # since the last conv layer has next_channels=None, which turns off top_down_on
                z = (
                    z + td_prev
                )  # td_prev is already shaped to match z through _next_readout_to_last_map

        z = z + self.bias
        z = self.pre_relu(z)
        z = self.relu(z)
        return z


class RecurrentReadoutBU(nn.Module):
    """
    Kietzmann et al., 2019
    - global average pooling
    - linear readout + lateral recurrence:
        allows the network to sustain categorization responses without depending on continuous bottom-up input.
    """

    def __init__(
        self, in_channels: int, num_classes: int, lateral_type: str, use_wn: bool = True
    ):
        """
        lateral_type: "self" or "full". self = self-connection
        use_wn: whether to use weight normalization
        """
        super().__init__()
        assert lateral_type in ["self", "full"]
        self.lateral_type = lateral_type
        self.in_channels = in_channels
        self.num_classes = num_classes

        # pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # shape (B,C,H,W) -> (B,C,1,1)

        # bottom-up FC
        fc = nn.Linear(in_channels, num_classes, bias=True)
        self.bottom_up = weight_norm(fc) if use_wn else fc

        # add lateral recurrence if specified
        if lateral_type == "self":
            self.w = nn.Parameter(torch.tensor(0.1))
        elif lateral_type == "full":
            lat = nn.Linear(num_classes, num_classes, bias=False)
            self.lateral = weight_norm(lat) if use_wn else lat

        self.bias = nn.Parameter(torch.zeros(num_classes))

        # hooks for logits
        self.logits = nn.Identity()

    def forward(
        self,
        bu_prev: Optional[torch.Tensor],
        lateral_prev: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        bu_prev: bottom up input from the previous time step. shape (B,C,H,W) or None
        lateral_prev: lateral state from the previous time step. shape (B,num_classes) or None
        """
        if bu_prev is None:
            assert (
                lateral_prev is not None
            ), "must provide lateral_prev as zero state if bu_prev is None."
            return torch.zeros_like(lateral_prev)

        h_in = self.pool(bu_prev).flatten(1)  # shape (B, in_channels)
        z = self.bottom_up(h_in)  # shape (B, num_classes)

        if self.lateral_type == "self":
            z = z + torch.relu(self.w) * lateral_prev  # make the scalar non-negative
        elif self.lateral_type == "full":
            z = z + self.lateral(lateral_prev)

        z = z + self.bias
        return self.logits(z)


class RecurrentNetBU(nn.Module):
    """recurrent net with biological unrolling (bottom-up, lateral, top-down)"""

    def __init__(
        self,
        network_type: str,
        conv_kernel_size: int,
        num_classes: int,
        num_timesteps: int,
        channels: Optional[List[int]] = None,
        input_hw: Optional[tuple[int, int]] = (96, 96),
        use_wn: bool = True,
    ):
        super().__init__()
        if network_type not in NETWORK_TYPES:
            raise ValueError(f"Unsupported recurrent network type: {network_type}")
        if channels is None:
            if "-w" not in network_type:
                channels = [64, 64, 96, 96, 128, 128]
            else:  # wide versions with parameter matching; ~4M params
                assert conv_kernel_size == 5
                if network_type == "BR-w":
                    channels = [96, 96, 192, 192, 224, 224]
                elif network_type == "BL-w":
                    channels = [64, 64, 96, 96, 176, 176]
                elif network_type == "BT-w":
                    channels = [64, 64, 96, 96, 192, 192]
                else:
                    raise ValueError(
                        f"Unknown network_type {network_type} for wide version."
                    )
        print("Channels:", channels)
        assert num_timesteps >= len(
            channels
        ), "biological unrolling requires num_timesteps >= num_layers"
        self.network_type = network_type
        self.num_classes = num_classes
        self.num_timesteps = num_timesteps
        self.num_layers = len(channels)

        # determine connections
        self.lateral_on = "L" in network_type
        self.top_down_on = "T" in network_type
        self.ramp_up = "R" in network_type
        if self.ramp_up:
            assert (
                not self.lateral_on and not self.top_down_on
            ), "Ramp-up (R) should not be combined with L/T."

        # building conv layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            next_channels = (
                channels[i_layer + 1]
                if self.top_down_on and i_layer < self.num_layers - 1
                else None
            )
            in_channels = channels[i_layer - 1] if i_layer >= 1 else 3
            self.layers.append(
                RecurrentLayerBU(
                    in_channels=in_channels,
                    out_channels=channels[i_layer],
                    next_channels=next_channels,
                    kernel_size=conv_kernel_size,
                    lateral_on=self.lateral_on,
                    top_down_on=self.top_down_on,
                    ramp_up=self.ramp_up,
                    use_wn=use_wn,
                )
            )

        if self.top_down_on or self.lateral_on:
            readout_lateral = "full"  # BL/BT readout lateral weights
        else:
            readout_lateral = "self"  # BR readout self-connection

        self.readout = RecurrentReadoutBU(
            in_channels=channels[-1],
            num_classes=num_classes,
            lateral_type=readout_lateral,
            use_wn=use_wn,
        )

        self.input_hw = input_hw
        # Feedback connections from readout to last conv layer
        # top-down input is drawn from the readout layer of the network.
        # a fully connected layer is used for top-down connections as opposed to
        # the convolutional layer that is used elsewhere.
        if self.top_down_on:
            H, W = input_hw
            # max pooling occurs before convolution except the first layer
            H_last = H // (2 ** (self.num_layers - 1))
            W_last = W // (2 ** (self.num_layers - 1))
            out_dim = channels[-1] * H_last * W_last
            fc_td = nn.Linear(num_classes, out_dim, bias=False)
            self.readout_to_last = weight_norm(fc_td) if use_wn else fc_td
            self._last_hw = (H_last, W_last)

        # one pool before each conv layer except the first
        self.pools = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=2, stride=2) for _ in range(self.num_layers - 1)]
        )

        # collect activations
        self._act_collector = None

    def _readout_to_last_map(self, h_prev: torch.Tensor) -> torch.Tensor:
        """
        Produce a (B, C_last, H_last, W_last) tensor from previous readout state.
        """
        batch_size = h_prev.size(0)
        C_last = self.layers[-1].bottom_up.out_channels
        H_last, W_last = self._last_hw
        # Projects readout class vector back to full spatial volume of last layer
        td = self.readout_to_last(h_prev).view(batch_size, C_last, H_last, W_last)
        return td

    def forward(self, x0: torch.Tensor) -> List[torch.Tensor]:
        prev_states = [None] * self.num_layers
        prev_readout = torch.zeros(
            (x0.size(0), self.num_classes), device=x0.device, dtype=x0.dtype
        )  # batch_size x classes

        outputs = []
        for t in range(self.num_timesteps):
            if self._act_collector is not None:
                self._act_collector.set_ctx(t=t)

            curr_states = [None] * self.num_layers
            for m in range(self.num_layers):
                if t < m:
                    # biological unrolling: layer inactive until FF input arrives
                    curr_states[m] = None
                    continue

                # bottom-up input comes from previous timestep
                if m == 0:
                    bu = x0
                else:
                    assert (
                        prev_states[m - 1] is not None
                    ), "Lower layer should be active by the time this layer activates."
                    bu = self.pools[m - 1](
                        prev_states[m - 1]
                    )  # max pooling before conv except first layer

                # top-down input from previous timestep
                td = None
                if self.top_down_on:
                    if m < self.num_layers - 1:
                        td = prev_states[m + 1]
                    else:
                        td = self._readout_to_last_map(prev_readout)
                curr_states[m] = self.layers[m](bu, prev_states[m], td)

            readout_t = self.readout(prev_states[-1], prev_readout)
            outputs.append(readout_t)
            prev_states = curr_states
            prev_readout = readout_t
        return outputs


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None):
        """Focal loss for binary classification with optional positive weight.
        Downweights easy examples and focuses on hard examples.
        Optionally applies a positive weight to the loss for positive examples to upweight positive examples.
        """
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    def forward(self, logits, targets):
        bce = self.bce_loss(logits, targets)  # -log(p)
        pt = torch.exp(-bce)
        focal_loss = (1 - pt) ** self.gamma * bce
        return focal_loss


class RecurrentNetMultiLabel(pl.LightningModule):
    """Recurrent network for multi-label classification (agnostic to object depths)"""

    def __init__(
        self,
        recurrent_net: nn.Module,
        num_classes: int,
        biological_unrolling: bool = False,
        num_pos_classes: Optional[int] = None,
        lr: float = 1e-4,
        lr_scheduler: Optional[str] = "cosine",
        loss_type: str = "bce",
        gamma: Optional[float] = 2.0,  # for focal loss
        pos_weight: bool = False,
        w_mode: str = "big_weight_on_last_T",
        max_epochs: int = 30,
        prob_threshold: float = 0.5,
    ):
        super().__init__()
        self.recurrent_net = recurrent_net
        self.num_classes = num_classes
        self.biological_unrolling = biological_unrolling
        self.num_timesteps = recurrent_net.num_timesteps
        self.lr = lr
        self.lr_scheduler = lr_scheduler
        self.w_mode = w_mode
        self.max_epochs = max_epochs
        self.prob_threshold = prob_threshold

        # weights for each time step
        mask_T = 0
        if self.biological_unrolling:
            assert (
                self.num_timesteps >= self.recurrent_net.num_layers
            ), "biological unrolling requires num_timesteps >= num_layers"
            mask_T = self.recurrent_net.num_layers

        t_weights = timestep_weights(self.num_timesteps, mask_T=mask_T, mode=w_mode)
        print("Timestep weights:", t_weights)
        self.register_buffer("timestep_weights", t_weights)

        if pos_weight:
            assert (
                num_pos_classes is not None
            ), "num_pos_classes must be specified for bce_pos_weight loss"
            num_neg_classes = num_classes - num_pos_classes
            pos_weight = torch.tensor([num_neg_classes / num_pos_classes]).clamp_min(
                1.0
            )
        else:
            pos_weight = None

        if loss_type == "bce":
            self.loss_fn = torch.nn.BCEWithLogitsLoss(
                reduction="none", pos_weight=pos_weight
            )
        elif loss_type == "focal_bce":
            self.loss_fn = FocalLoss(gamma=gamma, pos_weight=pos_weight)

        # micro: Add up TP, FP, FN across all labels first, then compute one global precision/recall/F1
        # macro: Compute F1 for each label separately, then take the arithmetic mean of F1s across all classes
        # The AP score summarizes a precision-recall curve as an weighted mean of precisions at each threshold
        # with the difference in recall from the previous threshold as weigh
        self.micro_f1 = MultilabelF1Score(
            num_labels=num_classes, average="micro", threshold=self.prob_threshold
        )
        self.macro_f1 = MultilabelF1Score(
            num_labels=num_classes, average="macro", threshold=self.prob_threshold
        )

    def forward(self, x):
        return self.recurrent_net(x)

    def _batch_simple_stats(
        self, logits: torch.Tensor, pair: torch.Tensor, threshold: float
    ):
        probs = torch.sigmoid(logits)  # batch_size x num_classes
        front = pair[:, 0].long()
        back = pair[:, 1].long()

        # Get the indices of the top k predictions
        def get_topk_pred(probs, k=2):
            topk = probs.topk(k=k, dim=1).indices  # shape: batch_size x k

            # Check if the true front and back objects are present in the top 2 predictions
            has_front = (topk == front[:, None]).any(dim=1)
            has_back = (topk == back[:, None]).any(dim=1)

            # Calculate the accuracies
            front_in_topk_acc = has_front.float().mean()
            back_in_topk_acc = has_back.float().mean()
            topk_both_acc = (has_front & has_back).float().mean()

            return front_in_topk_acc, back_in_topk_acc, topk_both_acc

        front_in_top2_acc, back_in_top2_acc, top2_both_acc = get_topk_pred(probs, k=2)
        front_in_top5_acc, back_in_top5_acc, top5_both_acc = get_topk_pred(probs, k=5)

        # For monitoring the number of predictions above the threshold
        counts = (probs >= threshold).sum(dim=1)
        pred_count_mean = counts.float().mean()

        return {
            "front_in_top2": front_in_top2_acc,
            "back_in_top2": back_in_top2_acc,
            "top2_both": top2_both_acc,
            "front_in_top5": front_in_top5_acc,
            "back_in_top5": back_in_top5_acc,
            "top5_both": top5_both_acc,
            "pred_count_mean": pred_count_mean,
        }

    def _step(self, batch, stage):
        x, y, pair = batch
        logits_list = self(x)

        # LOSS CALCULATION
        # iterate across time steps: self.loss_fn: (B, C) -> .mean(1): (B,) -> stack: (T, B)
        losses = torch.stack(
            [self.loss_fn(logits, y).mean(1) for logits in logits_list]
        )
        # sum across time steps and average over batch
        loss = (losses * self.timestep_weights.view(-1, 1)).sum(0).mean()

        # ACCURACY CALCULATION
        with torch.no_grad():
            self.log(f"{stage}_loss", loss.float(), prog_bar=True)

            y = y.to(torch.int32)
            self.log(
                f"{stage}_micro_f1", self.micro_f1(logits_list[-1], y), prog_bar=True
            )
            self.log(
                f"{stage}_macro_f1", self.macro_f1(logits_list[-1], y), prog_bar=True
            )
            stats = self._batch_simple_stats(logits_list[-1], pair, self.prob_threshold)
            self.log_dict(
                {f"{stage}_{k}": v for k, v in stats.items()},
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=x.size(0),
                sync_dist=True,
            )
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        self._step(batch, "val")

    def test_step(self, batch, _):
        self._step(batch, "test")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        try:
            steps_per_epoch = len(self.trainer.datamodule.train_dataloader())
        except (AttributeError, TypeError):
            # Fallback if datamodule isn't used or ready (e.g. during sanity checks)
            steps_per_epoch = 1

        if self.lr_scheduler == "cosine_per_batch":
            # cosine reaches eta_min after 10 epochs worth of updates; lr changes a tiny amount every batch;
            sch = CosineAnnealingLR(
                opt,
                T_max=10 * steps_per_epoch,  # 10‑epoch curve
            )

            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": sch, "interval": "step"},
            }

        elif self.lr_scheduler == "cosine_per_epoch":
            # LR drops sharply once per epoch; at epoch 10 it reaches the chosen floo
            sch = CosineAnnealingLR(
                opt, T_max=10, eta_min=self.lr * 1e-2  # 1 % of base LR instead of ~0
            )
            return {"optimizer": opt, "lr_scheduler": sch}

        elif self.lr_scheduler == "cosine_with_warm_restarts":
            sch = CosineAnnealingWarmRestarts(
                opt,
                T_0=10,  # first cycle length = 10 epochs
                T_mult=1,  # keep every cycle length = 10
                eta_min=self.lr * 1e-2,
            )

            return {"optimizer": opt, "lr_scheduler": sch}

        elif self.lr_scheduler == "one_cycle":
            total_steps = self.trainer.max_epochs * steps_per_epoch

            sch = OneCycleLR(
                opt,
                max_lr=self.lr,
                total_steps=total_steps,
                pct_start=0.1,
                div_factor=25,
                final_div_factor=1e4,
            )

            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": sch, "interval": "step"},
            }
