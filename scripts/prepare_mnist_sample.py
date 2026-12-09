"""Convert a small subset of the public MNIST IDX files to class folders."""
import argparse
import gzip
from pathlib import Path
import random
import struct

from PIL import Image


def read_mnist(images_path, labels_path):
    with gzip.open(images_path, "rb") as stream:
        magic, count, rows, columns = struct.unpack(">IIII", stream.read(16))
        if magic != 2051: raise ValueError(f"Unexpected MNIST image magic number {magic}")
        images = stream.read()
    with gzip.open(labels_path, "rb") as stream:
        magic, label_count = struct.unpack(">II", stream.read(8))
        if magic != 2049: raise ValueError(f"Unexpected MNIST label magic number {magic}")
        labels = stream.read()
    if count != label_count or len(images) != count * rows * columns or len(labels) != count:
        raise ValueError("MNIST image and label files have inconsistent lengths")
    return images, labels, rows, columns


def prepare(source, output, per_class=24, classes=(0, 1), seed=0):
    if per_class < 3: raise ValueError("per_class must be at least 3 for train/validation/test splits")
    images, labels, rows, columns = read_mnist(source / "train-images-idx3-ubyte.gz",
                                                source / "train-labels-idx1-ubyte.gz")
    selected = {label: [] for label in classes}
    for index, label in enumerate(labels):
        if label in selected:
            selected[label].append(index)
    rng=random.Random(seed)
    for indices in selected.values(): rng.shuffle(indices)
    selected={label:indices[:per_class] for label,indices in selected.items()}
    if any(len(indices) != per_class for indices in selected.values()):
        raise ValueError("Not enough examples for every requested class")
    if output.exists():
        existing=list(output.glob("*/*.png"))
        if existing and len(existing) != per_class*len(classes):
            raise ValueError(f"Output already contains {len(existing)} images; choose a new output folder")
    for label, indices in selected.items():
        folder = output / str(label)
        folder.mkdir(parents=True, exist_ok=True)
        for ordinal, index in enumerate(indices):
            start = index * rows * columns
            pixels = images[start:start + rows * columns]
            Image.frombytes("L", (columns, rows), pixels).save(folder / f"{ordinal:04d}.png")
    return {str(label): len(indices) for label, indices in selected.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/mnist"))
    parser.add_argument("--output", type=Path, default=Path("datasets/mnist-folder"))
    parser.add_argument("--per-class", type=int, default=24)
    parser.add_argument("--classes", default="0,1", help="Comma-separated class labels, e.g. 0-9 for all MNIST digits")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    classes=[]
    for part in args.classes.split(","):
        if "-" in part:
            low,high=(int(value) for value in part.split("-",1))
            classes.extend(range(low,high+1))
        else:
            classes.append(int(part))
    print(prepare(args.source, args.output, args.per_class,tuple(classes),args.seed))


if __name__ == "__main__": main()
