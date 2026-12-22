"""Post-selection evaluation detail: confusion matrix, wrong predictions and Grad-CAM heat maps.

Everything here runs on the held-out test set after the architecture has been chosen.
"""
import json
import random
from pathlib import Path

import torch
from torch import nn

from .training import resolve_device

THUMBNAIL_SIZE = 128


def collect_predictions(model, loader, device="auto"):
    """Return (true labels, softmax probabilities) in loader order."""
    device = resolve_device(device)
    model = model.to(device).eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for images, target in loader:
            probabilities.append(torch.softmax(model(images.to(device)), dim=1).cpu())
            labels.append(target.cpu())
    if not labels:
        raise ValueError("Evaluation loader is empty")
    return torch.cat(labels), torch.cat(probabilities)


def classification_report(labels, predictions, class_names):
    """Confusion matrix (rows actual, columns predicted) with per-class and macro scores."""
    count = len(class_names)
    matrix = [[0] * count for _ in range(count)]
    for actual, predicted in zip(labels, predictions):
        matrix[int(actual)][int(predicted)] += 1
    per_class = []
    for index, name in enumerate(class_names):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_total = sum(row[index] for row in matrix)
        precision = true_positive / predicted_total if predicted_total else None
        recall = true_positive / support if support else None
        if recall is None:
            f1 = None
        else:
            f1 = 2 * true_positive / (support + predicted_total)
        per_class.append({"class": name, "precision": precision, "recall": recall, "f1": f1, "support": support})

    def macro(key):
        values = [row[key] for row in per_class if row[key] is not None]
        return sum(values) / len(values) if values else None

    return {"confusion_matrix": {"labels": list(class_names), "matrix": matrix}, "per_class": per_class,
            "macro_precision": macro("precision"), "macro_recall": macro("recall"), "macro_f1": macro("f1")}


def grad_cam(model, image, class_index):
    """Heat map in [0, 1] at input resolution for the last convolution; None if there is nothing to show."""
    convolutions = [module for module in model.modules()
                    if isinstance(module, nn.Conv2d) and module.kernel_size[0] > 1]
    if not convolutions:
        return None
    captured = {}
    handle = convolutions[-1].register_forward_hook(lambda module, inputs, output: captured.update(output=output))
    try:
        model.eval()
        with torch.enable_grad():
            device = next(model.parameters()).device
            batch = image[None].to(device).requires_grad_(True)
            score = model(batch)[0, class_index]
            activation = captured["output"]
            gradient = torch.autograd.grad(score, activation)[0]
    finally:
        handle.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = torch.relu((weights * activation).sum(dim=1, keepdim=True)).detach()
    heat = nn.functional.interpolate(heat, size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0].cpu()
    peak = float(heat.max())
    return heat / peak if peak > 0 else None  # nothing to highlight


def _to_image(tensor):
    from PIL import Image
    pixels = (tensor.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous()
    height, width = pixels.shape[:2]
    image = Image.frombytes("RGB", (width, height), bytes(pixels.reshape(-1).tolist()))
    return image.resize((THUMBNAIL_SIZE, THUMBNAIL_SIZE))


def _overlay(image, heat):
    """Blend a blue-to-red heat map over the image."""
    heat = heat.clamp(0, 1)
    colour = torch.stack([heat, 1 - (2 * heat - 1).abs(), 1 - heat])
    alpha = 0.15 + 0.45 * heat
    return (1 - alpha) * image[:3] + alpha * colour


def _source_name(dataset, index):
    while hasattr(dataset, "indices"):
        index, dataset = dataset.indices[index], dataset.dataset
    samples = getattr(dataset, "samples", None)
    return Path(samples[index][0]).name if samples else None


def select_mistakes(labels, probabilities, limit=24, seed=0):
    """Most confident mistakes first, then a seeded random fill from the remaining mistakes."""
    confidence, predicted = probabilities.max(dim=1)
    wrong = [i for i in range(len(labels)) if int(predicted[i]) != int(labels[i])]
    wrong.sort(key=lambda i: (-float(confidence[i]), i))
    head = wrong[:limit // 2]
    rest = wrong[limit // 2:]
    return head + random.Random(seed).sample(rest, min(len(rest), limit - len(head)))


def build_review(model, dataset, labels, probabilities, class_names, out_dir, *, seed=0, explain=True, limit=24):
    """Write thumbnails (and heat maps) for misclassified test images; return their description."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, files = [], []
    for number, index in enumerate(select_mistakes(labels, probabilities, limit, seed)):
        image = dataset[index][0]
        scores, classes = probabilities[index].topk(min(3, len(class_names)))
        record = {"test_index": index, "filename": _source_name(dataset, index),
                  "true": class_names[int(labels[index])], "predicted": class_names[int(classes[0])],
                  "confidence": float(scores[0]),
                  "top3": [{"class_name": class_names[int(c)], "score": float(s)} for s, c in zip(scores, classes)],
                  "image": f"wrong_{number}.png", "heatmap": None}
        _to_image(image).save(out_dir / record["image"])
        files.append(record["image"])
        heat = grad_cam(model, image, int(classes[0])) if explain else None
        if heat is not None:
            record["heatmap"] = f"cam_{number}.png"
            _to_image(_overlay(image, heat)).save(out_dir / record["heatmap"])
            files.append(record["heatmap"])
        records.append(record)
    (out_dir / "wrong_predictions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    files.append("wrong_predictions.json")
    return {"generated": True, "wrong_predictions": records, "files": files,
            "mistake_count": int((probabilities.argmax(dim=1) != labels).sum())}
