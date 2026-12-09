"""Validation metrics and measured model resource metrics."""
import time
import statistics
import platform
import sys
import torch
from .builder import parameter_count
from .training import resolve_device, _pass
from torch import nn


def profile_macs(model, input_shape):
    """Estimate Conv2d/Linear MACs; pooling, activations and tensor ops are excluded."""
    counts = {"macs": 0}
    handles = []

    def conv_hook(module, inputs, output):
        kernel = module.kernel_size[0] * module.kernel_size[1]
        per_output = (module.in_channels // module.groups) * kernel
        counts["macs"] += int(output.numel() * per_output)

    def linear_hook(module, inputs, output):
        counts["macs"] += int(output.numel() * module.in_features)

    for module in model.modules():
        if isinstance(module, nn.Conv2d): handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear): handles.append(module.register_forward_hook(linear_hook))
    try:
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        with torch.inference_mode(): model(torch.zeros((1, *input_shape), device=device))
        return {"macs": counts["macs"], "flops": 2 * counts["macs"],
                "flops_convention": "2 FLOPs per MAC; Conv2d and Linear only; pooling, activations, normalization and tensor operations excluded",
                "profiling_method": "PyTorch module forward hooks"}
    finally:
        for handle in handles: handle.remove()


def hardware_metadata(device):
    """Return reproducibility metadata without inventing unavailable CPU memory values."""
    device = torch.device(device)
    cuda_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    cuda_memory = (torch.cuda.get_device_properties(device).total_memory
                   if device.type == "cuda" else None)
    return {"device": str(device), "cpu_model": platform.processor() or platform.machine(),
            "gpu_model": cuda_name, "device_memory_bytes": cuda_memory,
            "cuda_version": torch.version.cuda, "pytorch_version": torch.__version__,
            "python_version": sys.version.split()[0], "operating_system": platform.platform()}


def _percentile(values, percentile):
    ordered = sorted(values)
    if len(ordered) == 1: return ordered[0]
    position = (len(ordered)-1) * percentile
    lower = int(position); upper = min(lower+1, len(ordered)-1)
    fraction = position-lower
    return ordered[lower] * (1-fraction) + ordered[upper] * fraction


def evaluate_gaussian_noise_robustness(model, loader, device="auto", *, noise_std=.1, seed=0):
    """Measure validation accuracy under deterministic additive Gaussian pixel noise.

    Inputs are clipped to [0,1]. This is a narrow corruption-robustness metric, not
    adversarial robustness or a claim of general robustness.
    """
    if noise_std <= 0:
        raise ValueError("noise_std must be positive")
    device=resolve_device(device); model=model.to(device); model.eval()
    generator=torch.Generator(device=device).manual_seed(seed)
    correct=total=0
    with torch.inference_mode():
        for images,labels in loader:
            images=images.to(device); labels=labels.to(device)
            noisy=(images+torch.randn(images.shape,device=device,generator=generator)*noise_std).clamp_(0,1)
            predictions=model(noisy).argmax(dim=1)
            correct += int((predictions==labels).sum().item()); total += labels.numel()
    if total == 0: raise ValueError("Robustness evaluation loader is empty")
    return {"robustness_accuracy":correct/total,"robustness_sample_count":total,
            "robustness_test":"additive_gaussian_pixel_noise",
            "robustness_noise_std":noise_std,"robustness_seed":seed,
            "robustness_input_clip":[0.0,1.0]}


def evaluate_model(model, loader, device="auto", latency_batches=20, warmup_iterations=3):
    if latency_batches < 1 or warmup_iterations < 0:
        raise ValueError("latency_batches must be positive and warmup_iterations nonnegative")
    device=resolve_device(device); model=model.to(device)
    memory_available = device.type == "cuda"
    metrics=_pass(model, loader, nn.CrossEntropyLoss(), device)
    params=parameter_count(model)
    size_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values())
    latency=None; latency_avg=None; latency_median=None
    measurements=[]
    try:
        model.eval(); sample=None
        for images, _ in loader:
            sample=images[:1].to(device); break
        if sample is not None:
            # Exclude validation metric collection from the inference-memory peak.
            if memory_available: torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                for _ in range(warmup_iterations): model(sample)
                if device.type == "cuda": torch.cuda.synchronize(device)
                for _ in range(max(1, latency_batches)):
                    if device.type == "cuda": torch.cuda.synchronize(device)
                    start=time.perf_counter(); model(sample)
                    if device.type == "cuda": torch.cuda.synchronize(device)
                    measurements.append(time.perf_counter()-start)
                latency_avg=statistics.mean(measurements)
                latency_median=statistics.median(measurements)
                latency=latency_avg
    except (RuntimeError, StopIteration):
        latency=None
    if memory_available:
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
    else:
        peak_allocated = peak_reserved = None
    input_shape = None
    try:
        sample = next(iter(loader))[0][:1].to(device)
        input_shape = tuple(sample.shape[1:])
        profiling = profile_macs(model, input_shape)
        profiling_status = "estimated"
        profiling_error = None
    except Exception as exc:
        profiling = {"macs": None, "flops": None,
                     "flops_convention": "2 FLOPs per MAC; Conv2d and Linear only",
                     "profiling_method": "PyTorch module forward hooks"}
        profiling_status = "unavailable"
        profiling_error = f"{type(exc).__name__}: {exc}"
    hardware = hardware_metadata(device)
    return {**metrics, "parameter_count": params, "model_size_bytes": size_bytes,
            "latency_seconds_per_sample": latency, "latency_status": "measured" if latency is not None else "unavailable",
            "latency_average_seconds": latency_avg, "latency_median_seconds": latency_median,
            "latency_min_seconds": min(measurements) if latency is not None else None,
            "latency_max_seconds": max(measurements) if latency is not None else None,
            "latency_p90_seconds": _percentile(measurements,.90) if latency is not None else None,
            "latency_p95_seconds": _percentile(measurements,.95) if latency is not None else None,
            "latency_measurement_runs": latency_batches,
            "latency_warmup_iterations": warmup_iterations,
            "latency_batch_size": 1 if sample is not None else None,
            "input_shape": list(input_shape) if input_shape is not None else None,
            **profiling, "profiling_status": profiling_status, "profiling_error": profiling_error,
            "peak_cuda_memory_allocated_bytes": peak_allocated,
            "peak_cuda_memory_reserved_bytes": peak_reserved,
            "cuda_memory_status": "measured" if memory_available else "unavailable_on_cpu",
            "hardware": hardware, **hardware}
