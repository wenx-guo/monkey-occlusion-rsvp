"""Checkpoint discovery, architecture inspection, and Lightning loading."""

import contextlib
import io
import re
from pathlib import Path
from dnn import NETWORK_TYPES


def unique_checkpoint(model_root, model):
    if model.rstrip("0123456789") not in NETWORK_TYPES:
        raise ValueError(f"Unsupported recurrent model: {model}")
    paths = sorted(Path(model_root).glob(f"{model}_epoch=*-val_top5_both=*.ckpt"))
    if len(paths) != 1:
        raise ValueError(
            f"Expected one {model}_epoch=...-val_top5_both=...[-lr=...].ckpt "
            f"in {model_root}; found {len(paths)}"
        )
    match = re.fullmatch(
        r".+_epoch=(\d+)-val_top5_both=([0-9.]+)(?:-lr=[0-9.eE+-]+)?\.ckpt",
        paths[0].name,
    )
    if match is None:
        raise ValueError(f"Unrecognized checkpoint filename: {paths[0].name}")
    return paths[0], int(match[1]), float(match[2])


def inspect_checkpoint(path, model):
    import torch

    from dnn.model_architecture_bu import RecurrentNetBU

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert (
        "state_dict" in checkpoint and "epoch" in checkpoint
    ), "Not a Lightning checkpoint"
    state = {
        k[len("recurrent_net.") :]: v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith("recurrent_net.")
    }
    channels = []
    i = 0
    use_wn = any("parametrizations.weight.original1" in k for k in state)
    weight_name = "parametrizations.weight.original1" if use_wn else "weight"
    while f"layers.{i}.bottom_up.{weight_name}" in state:
        w = state[f"layers.{i}.bottom_up.{weight_name}"]
        channels.append(w.shape[0])
        i += 1
    assert len(channels) == 6, "Expected six BU convolutional layers"
    k = int(re.search(r"(\d+)$", model)[1])
    network = model[: -len(str(k))]
    assert all(
        state[f"layers.{i}.bottom_up.{weight_name}"].shape[2:] == (k, k)
        for i in range(6)
    ), "Kernel size does not match variant"
    classes = state[f"readout.bottom_up.{weight_name}"].shape[0]
    assert classes == 82, "Expected 82 output classes in the checkpoint"
    weights = checkpoint["state_dict"].get("timestep_weights")
    assert weights is not None, "Checkpoint lacks timestep_weights buffer"
    t = len(weights)
    with contextlib.redirect_stdout(io.StringIO()), torch.device("meta"):
        net = RecurrentNetBU(
            network_type=network,
            conv_kernel_size=k,
            num_classes=classes,
            num_timesteps=t,
            channels=channels,
            use_wn=use_wn,
        )
    score = None
    for callback in checkpoint.get("callbacks", {}).values():
        if isinstance(callback, dict) and callback.get("monitor") == "val_top5_both":
            if callback.get("best_model_score") is not None:
                score = float(callback["best_model_score"])
    optimizer_states = checkpoint.get("optimizer_states") or [{}]
    parameter_groups = optimizer_states[0].get("param_groups") or [{}]
    return {
        "initial_learning_rate": parameter_groups[0].get("initial_lr"),
        "trainable_parameters": sum(
            p.numel() for p in net.parameters() if p.requires_grad
        ),
        "channel_widths": ",".join(map(str, channels)),
        "checkpoint_epoch_zero_based": int(checkpoint["epoch"]),
        "checkpoint_timesteps": t,
        "validation_callback_score": score,
        "architecture_implementation": RecurrentNetBU.__name__,
        "num_classes": classes,
        "use_weight_norm": use_wn,
    }


def load_checkpoint_model(path, net=None, device="cpu"):
    """Reconstruct the network and restore the trained model with Lightning."""
    import torch

    from dnn.model_architecture_bu import RecurrentNetMultiLabel, RecurrentNetBU

    if net is None:
        variant = Path(path).name.split("_epoch=")[0]
        info = inspect_checkpoint(path, variant)
        kernel = int(re.search(r"(\d+)$", variant)[1])
        network = variant[: -len(str(kernel))]
        net = RecurrentNetBU(
            network_type=network,
            conv_kernel_size=kernel,
            num_classes=info["num_classes"],
            num_timesteps=info["checkpoint_timesteps"],
            channels=list(map(int, info["channel_widths"].split(","))),
            use_wn=info["use_weight_norm"],
        )

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    # Infer weighted-loss settings from checkpoint buffers.
    loss_kwargs = {}
    if "loss_fn.pos_weight" in checkpoint["state_dict"]:
        loss_kwargs.update(loss_type="bce", pos_weight=True, num_pos_classes=2)
    if "loss_fn.bce_loss.pos_weight" in checkpoint["state_dict"]:
        loss_kwargs.update(loss_type="focal_bce", pos_weight=True, num_pos_classes=2)
    model = RecurrentNetMultiLabel.load_from_checkpoint(
        path,
        map_location="cpu",
        recurrent_net=net,
        num_classes=82,
        biological_unrolling=True,
        strict=True,
        **loss_kwargs,
    )
    model.to(device)
    model.eval()
    model.freeze()
    return model
