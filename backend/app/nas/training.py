"""Minimal reproducible image-classification trainer."""
from dataclasses import asdict, dataclass
import copy
import logging
import time
import torch
from torch import nn


@dataclass
class TrainingConfig:
    epochs: int = 3
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    optimizer: str = "adam"
    patience: int = 3
    min_delta: float = 0.0
    monitor: str = "validation_loss"
    loss: str = "cross_entropy"
    device: str = "auto"
    seed: int = 0
    max_batches: int | None = None
    lr_scheduler: str = "none"


def resolve_device(requested="auto"):
    if requested == "auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _pass(model, loader, loss_fn, device, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches: break
        images, labels = images.to(device), labels.to(device, dtype=torch.long)
        if training: optimizer.zero_grad(set_to_none=True)
        singleton_batch_norm = training and labels.shape[0] == 1 and any(
            isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            for module in model.modules())
        if singleton_batch_norm:
            for module in model.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)): module.eval()
        with torch.set_grad_enabled(training):
            logits = model(images)
            if logits.ndim != 2 or logits.shape[0] != labels.shape[0]:
                raise ValueError(f"Model must return [batch, classes] logits; got {tuple(logits.shape)}")
            if not torch.isfinite(logits).all(): raise FloatingPointError("Model produced non-finite logits")
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss): raise FloatingPointError("Training produced non-finite loss")
            if training: loss.backward(); optimizer.step()
        if singleton_batch_norm:
            for module in model.modules():
                if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)): module.train()
        n = labels.size(0); loss_sum += loss.item()*n; correct += (logits.argmax(1)==labels).sum().item(); count += n
    if count == 0: raise ValueError("DataLoader produced no examples")
    return {"loss": loss_sum/count, "accuracy": correct/count, "sample_count": count}


def _scheduler(name, optimizer, epochs):
    if name == "none": return None
    if name == "cosine": return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "step": return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=.1)
    raise ValueError("lr_scheduler must be 'none', 'cosine' or 'step'")


def train_model(model, train_loader, validation_loader, config=None, checkpoint_path=None, genome=None,
                prune_callback=None, epoch_callback=None):
    config = config or TrainingConfig()
    if config.epochs < 1: raise ValueError("epochs must be at least one")
    if config.learning_rate <= 0 or config.weight_decay < 0: raise ValueError("Invalid optimizer parameters")
    if config.patience < 0 or config.min_delta < 0: raise ValueError("Early-stopping values must be nonnegative")
    if config.monitor not in ("validation_loss", "validation_accuracy"):
        raise ValueError("monitor must be validation_loss or validation_accuracy")
    if config.loss != "cross_entropy": raise ValueError("Only cross_entropy loss is supported in Phase 1")
    torch.manual_seed(config.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config.seed)
    if getattr(train_loader, "generator", None) is not None:
        train_loader.generator.manual_seed(config.seed)
    device = resolve_device(config.device); model.to(device)
    optimizer_name = config.optimizer.lower()
    if optimizer_name == "adam": optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    elif optimizer_name == "adamw": optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    elif optimizer_name == "sgd": optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, momentum=.9)
    else: raise ValueError("optimizer must be 'adam', 'adamw' or 'sgd'")
    scheduler = _scheduler(config.lr_scheduler, optimizer, config.epochs); pruned_at = None
    loss_fn = nn.CrossEntropyLoss(); history=[]; best=None; best_state=None; best_optimizer_state=None; best_epoch=0; stale=0
    start=time.perf_counter()
    for epoch in range(config.epochs):
        tr=_pass(model, train_loader, loss_fn, device, optimizer, config.max_batches)
        va=_pass(model, validation_loader, loss_fn, device, max_batches=config.max_batches)
        history.append({"epoch": epoch+1, "train": tr, "validation": va})
        if scheduler is not None:
            history[-1]["learning_rate"] = optimizer.param_groups[0]["lr"]
            scheduler.step()
        current = va["loss"] if config.monitor == "validation_loss" else va["accuracy"]
        improved = best is None or (current < best-config.min_delta if config.monitor == "validation_loss"
                                    else current > best+config.min_delta)
        if improved:
            best=current; best_epoch=epoch+1; stale=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_optimizer_state=copy.deepcopy(optimizer.state_dict())
        else: stale += 1
        if epoch_callback is not None:
            try: epoch_callback(epoch+1, config.epochs, va)
            except Exception: logging.getLogger(__name__).exception("Epoch callback failed; training continues")
        if config.patience > 0 and stale >= config.patience: break
        if prune_callback is not None and epoch+1 < config.epochs and prune_callback(epoch+1, va):
            pruned_at = epoch+1
            break
    if best_state is not None: model.load_state_dict(best_state)
    elapsed=time.perf_counter()-start
    if checkpoint_path:
        from pathlib import Path
        path=Path(checkpoint_path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "optimizer_state_dict": best_optimizer_state,
                    "epoch": best_epoch, "best_epoch": best_epoch, "best_validation_metric": best,
                    "training_config": asdict(config), "architecture_genome": genome.to_dict() if genome else None,
                    "random_seed": config.seed, "history": history}, path)
    return {"history": history, "training_seconds": elapsed, "device": str(device),
            "best_validation_metric": best, "best_epoch": best_epoch, "pruned_at_epoch": pruned_at}
