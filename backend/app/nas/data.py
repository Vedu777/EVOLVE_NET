"""Dataset helpers with deterministic splits and optional folder-image support."""
from dataclasses import dataclass
from pathlib import Path
import random
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset


@dataclass
class SplitInfo:
    train: int
    validation: int
    test: int
    seed: int


class AugmentedSubset(Dataset):
    """Apply opt-in random changes to training images only."""
    def __init__(self, subset, horizontal_flip=False, random_crop_padding=0, color_jitter=0.0):
        if not 0 <= random_crop_padding <= 16: raise ValueError("random_crop_padding must be between 0 and 16")
        if not 0 <= color_jitter <= .5: raise ValueError("color_jitter must be between 0 and 0.5")
        self.subset = subset
        self.horizontal_flip = horizontal_flip
        self.random_crop_padding = int(random_crop_padding)
        self.color_jitter = float(color_jitter)

    def __len__(self): return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        if self.horizontal_flip and torch.rand(()) < .5: image = image.flip(-1)
        pad = self.random_crop_padding
        if pad:
            # Shift the picture by up to `pad` pixels; the uncovered edge repeats the border.
            height, width = image.shape[-2:]
            padded = torch.nn.functional.pad(image.unsqueeze(0), (pad, pad, pad, pad), mode="replicate")[0]
            top, left = (int(torch.randint(0, 2 * pad + 1, ()).item()) for _ in range(2))
            image = padded[..., top:top + height, left:left + width]
        if self.color_jitter:
            brightness, contrast = (1 + (torch.rand(2) * 2 - 1) * self.color_jitter).tolist()
            mean = image.mean()
            image = (((image - mean) * contrast + mean) * brightness).clamp(0, 1)
        return image, label


def _labels_for(dataset):
    if isinstance(dataset, Subset):
        labels = _labels_for(dataset.dataset)
        return [labels[i] for i in dataset.indices]
    if isinstance(dataset, TensorDataset) and len(dataset.tensors) > 1:
        return dataset.tensors[1].tolist()
    for name in ("targets", "labels", "samples"):
        values = getattr(dataset, name, None)
        if values is not None:
            if name == "samples": return [sample[1] for sample in values]
            if isinstance(values, torch.Tensor): return values.tolist()
            return list(values)
    raise TypeError("Stratified splitting needs labels via dataset.targets, dataset.labels, or TensorDataset")


def _allocate_class_counts(count, fractions):
    active = [i for i, fraction in enumerate(fractions) if fraction > 0]
    if count < len(active): return None
    result = [0] * len(fractions)
    for index in active: result[index] = 1
    remaining = count - len(active)
    exact = [remaining * fractions[i] for i in active]
    bases = [int(value) for value in exact]
    for index, amount in zip(active, bases): result[index] += amount
    leftover = remaining - sum(bases)
    priorities = sorted(zip(active, exact), key=lambda pair: pair[1] - int(pair[1]), reverse=True)
    for index, _ in priorities[:leftover]: result[index] += 1
    return result


def split_indices(dataset, validation_fraction=.15, test_fraction=.15, seed=0, stratified=True):
    labels = _labels_for(dataset)
    size = len(labels)
    if size != len(dataset): raise ValueError(f"Dataset has {len(dataset)} samples but {size} labels")
    if size < 1: raise ValueError("At least one sample is required")
    if validation_fraction < 0 or test_fraction < 0 or validation_fraction+test_fraction >= 1:
        raise ValueError("Validation and test fractions must be nonnegative and sum to less than one")
    fractions = (1-validation_fraction-test_fraction, validation_fraction, test_fraction)
    rng = random.Random(seed)
    split_lists = [[], [], []]
    if not stratified:
        indices=list(range(size));rng.shuffle(indices)
        counts=_allocate_class_counts(size,fractions)
        if counts is None: raise ValueError("Dataset is too small for the requested splits")
        cursor=0
        for target,count in zip(split_lists,counts):target.extend(indices[cursor:cursor+count]);cursor+=count
        return tuple(split_lists)
    groups = {}
    for index, label in enumerate(labels): groups.setdefault(label, []).append(index)
    insufficient = []
    for label, indices in sorted(groups.items(), key=lambda item: str(item[0])):
        counts = _allocate_class_counts(len(indices), fractions)
        if counts is None:
            insufficient.append(f"{label!r} ({len(indices)} samples)")
            continue
        rng.shuffle(indices)
        cursor = 0
        for split, count in zip(split_lists, counts):
            split.extend(indices[cursor:cursor+count]); cursor += count
    if insufficient:
        required = sum(fraction > 0 for fraction in fractions)
        raise ValueError(f"Each class needs at least {required} samples for the requested splits; insufficient: {', '.join(insufficient)}")
    for split in split_lists: rng.shuffle(split)
    if not split_lists[0]: raise ValueError("Split fractions leave no training samples")
    return tuple(split_lists)


def make_loaders(dataset, batch_size=32, validation_fraction=.15, test_fraction=.15,
                 seed=0, num_workers=0, horizontal_flip=False, split_indices_override=None, stratified=True,
                 random_crop_padding=0, color_jitter=0.0):
    if batch_size < 1: raise ValueError("batch_size must be positive")
    if num_workers < 0: raise ValueError("num_workers cannot be negative")
    if split_indices_override is None:
        train, val, test=split_indices(dataset, validation_fraction, test_fraction, seed, stratified=stratified)
    else:
        train, val, test=(list(part) for part in split_indices_override)
        all_indices=train+val+test
        if len(set(all_indices))!=len(all_indices) or set(all_indices)!=set(range(len(dataset))):
            raise ValueError("Explicit dataset splits must partition every dataset index exactly once")
    train_dataset = Subset(dataset, train)
    if horizontal_flip or random_crop_padding or color_jitter:
        train_dataset = AugmentedSubset(train_dataset, horizontal_flip, random_crop_padding, color_jitter)
    generator = torch.Generator().manual_seed(seed)
    opts={"batch_size": batch_size, "num_workers": num_workers}
    loaders=(DataLoader(train_dataset, shuffle=True, generator=generator, **opts),
             DataLoader(Subset(dataset, val), shuffle=False, **opts),
             DataLoader(Subset(dataset, test), shuffle=False, **opts))
    return loaders, SplitInfo(len(train), len(val), len(test), seed)


def tensor_dataset(images, labels):
    images=torch.as_tensor(images, dtype=torch.float32)
    labels=torch.as_tensor(labels, dtype=torch.long)
    if images.shape[0] != labels.shape[0]: raise ValueError("Image and label counts differ")
    if images.ndim != 4: raise ValueError("Images must have shape [N,C,H,W]")
    if images.shape[0] == 0: raise ValueError("Image dataset is empty")
    if labels.ndim != 1: raise ValueError("Labels must be a one-dimensional class index array")
    if not torch.isfinite(images).all(): raise ValueError("Images contain non-finite values")
    if labels.min().item() < 0: raise ValueError("Labels must be nonnegative class indices")
    if images.max().item() > 1: images=images/255.0
    return TensorDataset(images, labels)


class ImageFolderDataset(Dataset):
    """Validated image-folder index that decodes images lazily to limit RAM use."""
    def __init__(self, samples, classes, image_size):
        self.samples=[(Path(path),int(label)) for path,label in samples]
        self.targets=[label for _,label in self.samples]
        self.classes=list(classes)
        self.class_to_idx={name:index for index,name in enumerate(self.classes)}
        self.image_size=tuple(image_size)

    def __len__(self): return len(self.samples)

    @property
    def tensors(self):
        """Materialize the legacy TensorDataset-style view on explicit request."""
        images=torch.stack([self[index][0] for index in range(len(self))])
        labels=torch.tensor(self.targets,dtype=torch.long)
        return images,labels

    def __getitem__(self,index):
        from PIL import Image
        path,label=self.samples[index]
        with Image.open(path) as image:
            image=image.convert("RGB").resize((self.image_size[1],self.image_size[0]))
            tensor=torch.frombuffer(bytearray(image.tobytes()),dtype=torch.uint8).reshape(
                self.image_size[0],self.image_size[1],3).permute(2,0,1).float()/255
        return tensor,torch.tensor(label,dtype=torch.long)


def image_folder_dataset(root, image_size=(32, 32), *, class_names=None,
                         max_samples_per_class=None, seed=0):
    """Index class folders, validate images, and decode one RGB image per sample on demand."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Folder datasets require Pillow. Install with: pip install Pillow") from exc
    root=Path(root)
    if not root.exists(): raise ValueError(f"Image dataset path does not exist: {root}")
    if not root.is_dir(): raise ValueError(f"Image dataset path is not a directory: {root}")
    if len(image_size) != 2 or min(image_size) < 1: raise ValueError("image_size must be (height, width) with positive values")
    discovered=sorted(p.name for p in root.iterdir() if p.is_dir())
    classes=discovered if class_names is None else list(map(str,class_names))
    unknown=sorted(set(classes)-set(discovered))
    if unknown: raise ValueError(f"Requested classes are missing from {root}: {unknown}")
    if not classes or len(set(classes)) != len(classes): raise ValueError("class_names must be non-empty and unique")
    if max_samples_per_class is not None and int(max_samples_per_class) < 1:
        raise ValueError("max_samples_per_class must be positive")
    if not classes: raise ValueError(f"No class directories found under {root}")
    samples=[]; class_counts={}; source_class_counts={}
    sampler=random.Random(int(seed))
    for label, name in enumerate(classes):
        files=sorted(p for p in (root/name).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
        if not files: raise ValueError(f"Class folder '{name}' is empty or contains no supported images")
        source_class_counts[name]=len(files)
        if max_samples_per_class is not None and len(files) > int(max_samples_per_class):
            files=sorted(sampler.sample(files,int(max_samples_per_class)))
        class_counts[name]=len(files)
        for path in files:
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as exc:
                raise ValueError(f"Invalid image {path}: {exc}") from exc
            samples.append((path,label))
    if not samples: raise ValueError(f"No supported image files found under {root}")
    dataset=ImageFolderDataset(samples,classes,image_size)
    return dataset, {"name": root.name, "source": str(root.resolve()), "classes": classes,
                     "num_samples": len(dataset), "num_classes": len(classes),
                     "input_shape": [3, *image_size], "channels": 3,
                     "task_type":"image_classification",
                     "preprocessing":{"color_mode":"RGB","resize_height_width":list(image_size),
                         "tensor_range":[0,1],"resampling":"Pillow default resize"},
                     "class_counts": class_counts,"source_class_counts":source_class_counts,
                     "sampled_per_class":max_samples_per_class,"sampling_seed":int(seed)}


def image_folder_partitions(root, image_size=(224,224), *, max_samples_per_class=None, seed=0):
    """Read official train/validation/test folders without merging or resplitting the test data."""
    root=Path(root)
    train_root=root/"Train" if (root/"Train").is_dir() else root/"train"
    val_root=next((root/name for name in ("Val","Validation","validation","val") if (root/name).is_dir()),None)
    test_root=root/"Test" if (root/"Test").is_dir() else root/"test"
    if not train_root.is_dir() or val_root is None or not test_root.is_dir():
        raise ValueError("Official partition layout requires Train, Val/Validation, and Test class folders")
    classes=sorted(p.name for p in train_root.iterdir() if p.is_dir())
    if not classes: raise ValueError("Official training partition has no class folders")
    roots=(train_root,val_root,test_root)
    partitions=[]; details=[]
    for split_index,split_root in enumerate(roots):
        dataset,meta=image_folder_dataset(split_root,image_size,class_names=classes,
            max_samples_per_class=max_samples_per_class,seed=seed+split_index)
        partitions.append(dataset);details.append(meta)
    import hashlib
    hashes={};removed=[]
    for split_name,dataset in zip(("train","validation","test"),partitions):
        for local_index,(path,label) in enumerate(dataset.samples):
            digest=hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
            hashes.setdefault(digest.hexdigest(),[]).append((split_name,local_index,path,label))
    # Keep one copy with test > validation > train priority so no exact image can
    # influence architecture selection if it also occurs in the held-out test set.
    kept={name:set() for name in ("train","validation","test")}
    priority={"test":0,"validation":1,"train":2}
    for duplicates in hashes.values():
        ordered=sorted(duplicates,key=lambda row:(priority[row[0]],str(row[2])))
        selected=ordered[0];kept[selected[0]].add(selected[1])
        for duplicate in ordered[1:]:
            removed.append({"split":duplicate[0],"path":str(duplicate[2]),"kept_path":str(selected[2]),"same_label":duplicate[3]==selected[3]})
    samples=[];indices=[];cursor=0
    for split_name,dataset,detail in zip(("train","validation","test"),partitions,details):
        retained=[row for index,row in enumerate(dataset.samples) if index in kept[split_name]]
        dataset.samples=retained;dataset.targets=[label for _,label in retained]
        detail["class_counts"]={name:sum(label==dataset.class_to_idx[name] for _,label in retained) for name in classes}
        samples.extend(retained)
        part=list(range(cursor,cursor+len(dataset)));indices.append(part);cursor+=len(dataset)
    combined=ImageFolderDataset(samples,classes,image_size)
    class_counts={name:sum(detail["class_counts"].get(name,0) for detail in details) for name in classes}
    return combined,{"name":root.name,"source":str(root.resolve()),"classes":classes,
        "num_samples":len(combined),"num_classes":len(classes),"input_shape":[3,*image_size],
        "channels":3,"task_type":"image_classification","class_counts":class_counts,
        "source_class_counts":{name:sum(detail["source_class_counts"].get(name,0) for detail in details) for name in classes},
        "official_partitions":{name:{"path":str(split_root.resolve()),"num_samples":len(dataset),
            "class_counts":detail["class_counts"]} for name,split_root,dataset,detail in zip(("train","validation","test"),roots,partitions,details)},
        "preprocessing":{"color_mode":"RGB","resize_height_width":list(image_size),
            "tensor_range":[0,1],"resampling":"Pillow default resize"},
        "dataset_split_protocol":"official_train_validation_test","partitioned":True,
        "exact_duplicate_removals":removed,"exact_duplicate_removal_count":len(removed),"split_indices":indices,
        "split_seed":int(seed),"sampled_per_class":max_samples_per_class}
