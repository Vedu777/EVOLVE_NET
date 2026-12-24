"""Convert validated sequential genomes into PyTorch models."""
import torch
from torch import nn
from .genome import Genome, validate_genome


class ResidualBlock(nn.Module):
    """Two-convolution residual block with a projection shortcut when shapes differ."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        padding=kernel_size//2
        self.conv1=nn.Conv2d(in_channels,out_channels,kernel_size,stride,padding,bias=False)
        self.norm1=nn.BatchNorm2d(out_channels)
        self.conv2=nn.Conv2d(out_channels,out_channels,kernel_size,1,padding,bias=False)
        self.norm2=nn.BatchNorm2d(out_channels)
        self.shortcut=(nn.Identity() if in_channels==out_channels and stride==1 else
                       nn.Sequential(nn.Conv2d(in_channels,out_channels,1,stride,bias=False),nn.BatchNorm2d(out_channels)))
        self.activation=nn.ReLU(inplace=True)

    def forward(self,x):
        residual=self.shortcut(x)
        x=self.activation(self.norm1(self.conv1(x)))
        x=self.norm2(self.conv2(x))
        return self.activation(x+residual)


class DepthwiseSeparableBlock(nn.Module):
    """A per-channel spatial convolution followed by a 1x1 convolution that mixes channels."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.depthwise=nn.Conv2d(in_channels,in_channels,kernel_size,stride,kernel_size//2,groups=in_channels,bias=False)
        self.norm1=nn.BatchNorm2d(in_channels)
        self.pointwise=nn.Conv2d(in_channels,out_channels,1,bias=False)
        self.norm2=nn.BatchNorm2d(out_channels)
        self.activation=nn.ReLU()

    def forward(self,x):
        x=self.activation(self.norm1(self.depthwise(x)))
        return self.activation(self.norm2(self.pointwise(x)))


class BuiltModel(nn.Module):
    def __init__(self, genome: Genome):
        super().__init__()
        validate_genome(genome)
        c, h, w = genome.input_shape
        modules = []
        for gene in genome.layers:
            p, kind = gene.params, gene.type
            if kind == "conv":
                modules.append(nn.Conv2d(c, p["out_channels"], p["kernel_size"], p.get("stride", 1), p.get("padding", 0)))
                c = p["out_channels"]
                h = (h + 2*p.get("padding", 0)-p["kernel_size"])//p.get("stride", 1)+1
                w = (w + 2*p.get("padding", 0)-p["kernel_size"])//p.get("stride", 1)+1
            elif kind == "residual":
                stride=p.get("stride",1); kernel=p.get("kernel_size",3)
                modules.append(ResidualBlock(c,p["out_channels"],kernel,stride))
                h=(h+stride-1)//stride; w=(w+stride-1)//stride
                c=p["out_channels"]
            elif kind == "depthwise_separable":
                stride=p.get("stride",1)
                modules.append(DepthwiseSeparableBlock(c,p["out_channels"],p.get("kernel_size",3),stride))
                h=(h+stride-1)//stride; w=(w+stride-1)//stride
                c=p["out_channels"]
            elif kind in ("max_pool", "avg_pool", "pool"):
                k = p.get("kernel_size", 2); stride = p.get("stride", k); padding = p.get("padding", 0)
                pool_type = p.get("pool_type", "max") if kind == "pool" else ("max" if kind == "max_pool" else "avg")
                modules.append(nn.MaxPool2d(k, stride, padding) if pool_type == "max" else nn.AvgPool2d(k, stride, padding))
                h, w = (h+2*padding-k)//stride+1, (w+2*padding-k)//stride+1
            elif kind == "global_avg_pool": modules.append(nn.AdaptiveAvgPool2d((1, 1))); h = w = 1
            elif kind == "batch_norm": modules.append(nn.BatchNorm2d(c))
            elif kind == "relu": modules.append(nn.ReLU(inplace=True))
            elif kind == "leaky_relu": modules.append(nn.LeakyReLU(inplace=True))
            elif kind == "gelu": modules.append(nn.GELU())
            elif kind == "dropout": modules.append(nn.Dropout(float(p["rate"])))
            elif kind == "flatten": modules.append(nn.Flatten()); c *= h*w; h = w = 1
            elif kind == "linear": modules.append(nn.Linear(c, p["out_features"])); c = p["out_features"]
            elif kind == "classifier": modules.append(nn.Linear(c, p["out_features"]))
        self.network = nn.Sequential(*modules)
        self.genome = genome.clone()
        self._validate_forward()

    def _validate_forward(self):
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                result = self(torch.zeros((2, *self.genome.input_shape)))
            expected = (2, self.genome.num_classes)
            if tuple(result.shape) != expected:
                raise ValueError(f"Model output shape {tuple(result.shape)} does not match {expected}")
        except (RuntimeError, KeyError, TypeError) as exc:
            raise ValueError(f"Could not build model for genome {self.genome.architecture_id}: {exc}") from exc
        finally:
            self.train(was_training)

    def forward(self, x): return self.network(x)


def build_model(genome): return BuiltModel(genome)


def parameter_count(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model):
    return {"architecture_id": model.genome.architecture_id,
            "input_shape": list(model.genome.input_shape),
            "num_classes": model.genome.num_classes,
            "layers": [{"name": name, "type": module.__class__.__name__}
                       for name, module in model.network.named_children()],
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
