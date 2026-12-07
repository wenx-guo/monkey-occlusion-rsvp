import torch
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
from dnn.model_architecture_bu import RecurrentNetBU


class ActivationCollector:
    def __init__(self, detach=True, to_cpu=True):
        self.detach = detach
        self.to_cpu = to_cpu
        self.activations = defaultdict(list)
        self._handles = []
        self._ctx = {}

    def set_ctx(self, **kwargs):
        self._ctx.update(kwargs)

    def _process(self, x: torch.Tensor) -> torch.Tensor:
        """Apply detachment and device settings before storing an activation."""
        if self.detach:
            x = x.detach()
        if self.to_cpu:
            x = x.cpu()
        return x

    def add(self, name: str, x: torch.Tensor, extra: Optional[Dict[str, Any]] = None):
        rec = dict(self._ctx)
        if extra:
            rec.update(extra)
        rec["tensor"] = self._process(x)
        self.activations[name].append(rec)

    def clear(self):
        self.activations = defaultdict(list)

    def remove(self):
        """Remove registered forward hooks and clear their handles."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def register_activation_collector(
    net: RecurrentNetBU, collector: ActivationCollector
) -> ActivationCollector:
    """Collect convolutional pre-activations, ReLU outputs, pooling, and readout.

    Hook names identify the layer and activation type. Context supplied to the
    collector associates activations with model timesteps.
    """
    net._act_collector = collector

    def make_hook(name: str, extra: Optional[Dict[str, Any]] = None):
        """Create a named hook with optional activation metadata."""

        def _hook(_module, _input, output):
            # when .register_forward_hook(func) is called, PyTorch passes in the module, its input, and its output
            collector.add(name, output, extra)

        return _hook

    for m, layer in enumerate(net.layers):
        collector._handles.append(
            layer.pre_relu.register_forward_hook(make_hook(f"conv-{m}"))
        )
        collector._handles.append(
            layer.relu.register_forward_hook(make_hook(f"relu-{m}"))
        )

    for k, pool in enumerate(net.pools):
        collector._handles.append(pool.register_forward_hook(make_hook(f"maxpool-{k}")))

    # global pooling and logits
    n_layers = len(net.layers)
    collector._handles.append(
        net.readout.pool.register_forward_hook(make_hook(f"global_pool-{n_layers}"))
    )
    collector._handles.append(
        net.readout.logits.register_forward_hook(make_hook(f"fc-{n_layers}"))
    )

    return collector
