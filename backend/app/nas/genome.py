"""Serializable sequential CNN genomes and validation."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any


# Layer types that carry out_channels and kernel_size and can be added, removed or recombined.
CONV_BLOCKS = ("conv", "residual", "depthwise_separable")


@dataclass
class LayerGene:
    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Genome:
    input_shape: tuple[int, int, int]
    num_classes: int
    layers: list[LayerGene]
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "input_shape": list(self.input_shape),
                "num_classes": self.num_classes,
                "layers": [{"type": x.type, **x.params} for x in self.layers]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Genome":
        layers = []
        for item in data["layers"]:
            item = dict(item)
            kind = item.pop("type")
            layers.append(LayerGene(kind, item))
        return cls(tuple(data["input_shape"]), int(data["num_classes"]), layers,
                   int(data.get("version", 1)))

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def architecture_id(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:16]

    def clone(self) -> "Genome":
        return Genome.from_dict(self.to_dict())


def validate_genome(genome: Genome, *, max_depth: int = 24,
                    max_channels: int = 512, max_width: int = 2048) -> None:
    if len(genome.input_shape) != 3:
        raise ValueError("input_shape must contain channels, height, and width")
    if not isinstance(genome.layers, list) or any(not isinstance(x, LayerGene) or not isinstance(x.params, dict) for x in genome.layers):
        raise ValueError("layers must be a list of LayerGene values with parameter dictionaries")
    c, h, w = genome.input_shape
    if min(c, h, w, genome.num_classes) < 1:
        raise ValueError("Input dimensions and number of classes must be positive")
    if len(genome.layers) < 2 or len(genome.layers) > max_depth:
        raise ValueError(f"Genome must contain 2 to {max_depth} layers")
    channels, height, width = c, h, w
    flattened = False
    global_pooled = False
    classes = 0
    for index, layer in enumerate(genome.layers):
        p, kind = layer.params, layer.type
        if kind == "conv":
            out, kernel = int(p.get("out_channels", 0)), int(p.get("kernel_size", 0))
            stride, padding = int(p.get("stride", 1)), int(p.get("padding", 0))
            if flattened or out < 1 or out > max_channels or kernel not in (1, 3, 5, 7) or stride < 1 or padding < 0 or padding >= kernel:
                raise ValueError(f"Invalid convolution at layer {index}")
            height = (height + 2 * padding - kernel) // stride + 1
            width = (width + 2 * padding - kernel) // stride + 1
            if min(height, width) < 1: raise ValueError(f"Convolution at layer {index} has invalid output shape")
            channels = out
        elif kind == "residual":
            out, kernel = int(p.get("out_channels",0)), int(p.get("kernel_size",3))
            stride=int(p.get("stride",1))
            if flattened or out < 1 or out > max_channels or kernel not in (1,3,5,7) or stride not in (1,2):
                raise ValueError(f"Invalid residual block at layer {index}")
            padding=kernel//2
            height=(height+2*padding-kernel)//stride+1
            width=(width+2*padding-kernel)//stride+1
            if min(height,width)<1: raise ValueError(f"Residual block at layer {index} has invalid output shape")
            channels=out
        elif kind == "depthwise_separable":
            out, kernel = int(p.get("out_channels",0)), int(p.get("kernel_size",3))
            stride=int(p.get("stride",1))
            if flattened or out < 1 or out > max_channels or kernel not in (3,5,7) or stride not in (1,2):
                raise ValueError(f"Invalid depthwise separable block at layer {index}")
            padding=kernel//2
            height=(height+2*padding-kernel)//stride+1
            width=(width+2*padding-kernel)//stride+1
            if min(height,width)<1: raise ValueError(f"Depthwise separable block at layer {index} has invalid output shape")
            channels=out
        elif kind in ("max_pool", "avg_pool", "pool"):
            pool_type = p.get("pool_type", "max")
            if kind == "pool" and pool_type not in ("max", "avg"):
                raise ValueError(f"Invalid pool_type at layer {index}")
            k = int(p.get("kernel_size", 2)); stride = int(p.get("stride", k))
            padding = int(p.get("padding", 0))
            height, width = (height + 2*padding-k)//stride+1, (width + 2*padding-k)//stride+1
            if flattened or k < 1 or stride < 1 or padding < 0 or min(height, width) < 1: raise ValueError(f"Invalid pooling at layer {index}")
        elif kind == "global_avg_pool":
            if flattened or global_pooled: raise ValueError("Global pooling must occur once before flattening")
            height = width = 1
            global_pooled = True
        elif kind == "batch_norm":
            if flattened: raise ValueError("Batch norm after flatten is unsupported")
        elif kind == "flatten":
            if flattened: raise ValueError("Genome may contain only one flatten layer")
            flattened = True
        elif kind == "linear":
            out = int(p.get("out_features", 0))
            if not flattened or out < 1 or out > max_width: raise ValueError(f"Invalid linear layer at {index}")
            channels = out
        elif kind == "classifier":
            if not flattened or int(p.get("out_features", -1)) != genome.num_classes:
                raise ValueError("Classifier must follow flatten/linear and match num_classes")
            classes += 1
        elif kind == "dropout":
            rate = float(p.get("rate", -1))
            if not 0 <= rate < 1: raise ValueError(f"Invalid dropout rate at layer {index}")
        elif kind not in ("relu", "leaky_relu", "gelu"):
            raise ValueError(f"Unsupported layer type: {kind}")
    if classes != 1 or genome.layers[-1].type != "classifier":
        raise ValueError("Genome must end in exactly one classifier")
