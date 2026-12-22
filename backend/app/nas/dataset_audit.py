"""Image-folder inspection, integrity checks, duplicate scan and reproducible metadata."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import statistics
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS={".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}
PARTITIONS={"train":("train","Train"),"validation":("validation","Validation","val","Val"),
            "test":("test","Test")}


def _find_partitions(root: Path):
    found={}
    for key,names in PARTITIONS.items():
        for name in names:
            if (root/name).is_dir(): found[key]=root/name;break
    return found


def inspect_image_folder(path, *, hash_images=True, max_representatives=4):
    root=Path(path).expanduser().resolve()
    if not root.is_dir(): raise ValueError(f"Dataset directory does not exist: {root}")
    partitions=_find_partitions(root)
    partitioned=len(partitions)==3
    roots=partitions if partitioned else {"all":root}
    classes=sorted({item.name for split_root in roots.values() for item in split_root.iterdir() if item.is_dir()})
    if not classes: raise ValueError("Dataset must contain one directory per class")
    all_paths=[];counts={};dims=[];formats=Counter();corrupt=[];hash_paths=defaultdict(list);total_bytes=0
    partition_counts={}
    digest=hashlib.sha256()
    for split_name,split_root in roots.items():
        split_counts={}
        for class_name in classes:
            folder=split_root/class_name
            files=sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS) if folder.is_dir() else []
            split_counts[class_name]=len(files)
            for item in files:
                all_paths.append((split_name,class_name,item))
                try:
                    with Image.open(item) as im:
                        im.verify()
                    with Image.open(item) as im:
                        dims.append((int(im.width),int(im.height),im.mode))
                    formats[item.suffix.lower()]+=1
                    stat=item.stat();total_bytes+=stat.st_size
                    rel=item.relative_to(root).as_posix()
                    digest.update(rel.encode());digest.update(str(stat.st_size).encode())
                    if hash_images:
                        image_digest=hashlib.sha256()
                        with item.open("rb") as stream:
                            for block in iter(lambda:stream.read(1024*1024),b""):image_digest.update(block)
                        file_hash=image_digest.hexdigest()
                        digest.update(file_hash.encode());hash_paths[file_hash].append({"split":split_name,"path":rel})
                except Exception as exc:
                    corrupt.append({"path":item.relative_to(root).as_posix(),"error":f"{type(exc).__name__}: {exc}"})
        partition_counts[split_name]=split_counts
    class_counts={name:sum(counts_by.get(name,0) for counts_by in partition_counts.values()) for name in classes}
    duplicates=[matches for matches in hash_paths.values() if len(matches)>1]
    cross_split_duplicates=[group for group in duplicates if len({item["split"] for item in group})>1]
    observed=[value for value in class_counts.values() if value>0]
    imbalance=(max(observed)/min(observed)) if observed else None
    split_totals={name:sum(values.values()) for name,values in partition_counts.items()}
    total=sum(split_totals.values())
    representatives={cls:[item.relative_to(root).as_posix() for _,category,item in all_paths
        if category==cls][:max_representatives] for cls in classes}
    warnings=[]
    if corrupt:warnings.append(f"{len(corrupt)} corrupt or unreadable image(s)")
    if cross_split_duplicates:warnings.append(f"{len(cross_split_duplicates)} exact-duplicate group(s) cross split boundaries")
    if not partitioned:warnings.append("No official train/validation/test folders found; runner must create seeded stratified splits")
    if partitioned:
        missing_partitions={split:[name for name,count in values.items() if count==0] for split,values in partition_counts.items()}
        missing_partitions={split:names for split,names in missing_partitions.items() if names}
        if missing_partitions:warnings.append("Every official split must contain images for every class: "+str(missing_partitions))
    if len(classes)<2:warnings.append("Classification requires at least two classes")
    empty_classes=[name for name,count in class_counts.items() if count==0]
    if empty_classes:warnings.append("Empty class folders: "+", ".join(empty_classes))
    ok=bool(total and len(classes)>=2 and not corrupt and not empty_classes and
        (not partitioned or not any(count==0 for values in partition_counts.values() for count in values.values())))
    return {"name":root.name,"path":str(root),"dataset_fingerprint":digest.hexdigest(),
        "fingerprint_protocol":"sha256 over relative paths, file sizes, and (when enabled) per-image sha256",
        "fingerprint_includes_image_hashes":bool(hash_images),"num_samples":total,"num_classes":len(classes),
        "classes":classes,"class_counts":class_counts,"class_imbalance_ratio":imbalance,
        "partitioned":partitioned,"partition_counts":split_totals,"partition_class_counts":partition_counts,
        "split_proportions":{name:(count/total if total else 0) for name,count in split_totals.items()},
        "image_dimensions":{"count":len(dims),"width_min":min((d[0] for d in dims),default=None),
            "width_max":max((d[0] for d in dims),default=None),"height_min":min((d[1] for d in dims),default=None),
            "height_max":max((d[1] for d in dims),default=None),
            "width_mean":statistics.mean(d[0] for d in dims) if dims else None,
            "height_mean":statistics.mean(d[1] for d in dims) if dims else None,
            "modes":dict(Counter(d[2] for d in dims))},
        "image_format_counts":dict(formats),
        "size_bytes":total_bytes,"corrupt_images":corrupt,"corrupt_image_count":len(corrupt),
        "exact_duplicate_groups":duplicates,"exact_duplicate_group_count":len(duplicates),
        "cross_partition_duplicate_groups":cross_split_duplicates,
        "representative_images":representatives,"validation_status":"valid" if ok else "invalid",
        "warnings":warnings,"description":"Image-folder classification dataset; class names are taken from the subfolder names."}
