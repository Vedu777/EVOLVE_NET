"""Safe extraction and inspection of user supplied image dataset archives."""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import uuid
import zipfile

from .dataset_audit import IMAGE_EXTENSIONS, inspect_image_folder


def _limits():
    return (int(os.getenv("EVOLVE_DATASET_UPLOAD_MAX_BYTES", str(512 * 1024 * 1024))),
            int(os.getenv("EVOLVE_DATASET_EXTRACT_MAX_BYTES", str(2 * 1024 * 1024 * 1024))),
            int(os.getenv("EVOLVE_DATASET_MAX_FILES", "20000")))


def compact_dataset_metadata(report):
    """Keep useful counts and summaries; avoid storing thousands of file paths in JSON."""
    return {key:value for key,value in report.items()
            if key not in {"path","source","exact_duplicate_groups","cross_partition_duplicate_groups","representative_images","corrupt_images"}}


def _safe_members(archive: zipfile.ZipFile):
    _, expanded_limit, file_limit = _limits()
    entries=archive.infolist()
    if len(entries)>file_limit: raise ValueError(f"Archive has too many entries (limit {file_limit})")
    total=0; files=[];seen=set()
    for entry in entries:
        name=entry.filename.replace("\\", "/")
        path=PurePosixPath(name)
        mode=(entry.external_attr >> 16) & 0xffff
        if path.is_absolute() or not name or any(part in {"..","."} for part in path.parts) or (path.parts and ":" in path.parts[0]):
            raise ValueError("ZIP contains an unsafe path")
        if stat.S_ISLNK(mode): raise ValueError("ZIP symbolic links are not allowed")
        if entry.flag_bits & 1:raise ValueError("Encrypted ZIP entries are not supported")
        if entry.is_dir():continue
        if name.startswith("__MACOSX/") or path.name==".DS_Store":continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported file in ZIP: {path.name}. Include image files only.")
        normalized=path.as_posix().casefold()
        if normalized in seen:raise ValueError("ZIP contains duplicate file paths")
        seen.add(normalized)
        total+=entry.file_size
        if total>expanded_limit:raise ValueError(f"Expanded dataset exceeds {expanded_limit // (1024*1024)} MiB")
        if entry.file_size and entry.compress_size==0:raise ValueError("ZIP contains an invalid compressed file")
        if entry.compress_size and entry.file_size/entry.compress_size>1000:raise ValueError("ZIP contains an unsafe compression ratio")
        files.append((entry,name))
    if not files:raise ValueError("ZIP contains no supported image files")
    return files


def store_uploaded_zip(stream, owner_id: str, display_name: str, storage_root: Path):
    """Stream, safely extract, audit, then atomically publish one private dataset."""
    upload_limit,_,_=_limits()
    owner_key=__import__("hashlib").sha256(owner_id.encode()).hexdigest()[:32]
    base=storage_root.resolve()/owner_key
    base.mkdir(parents=True,exist_ok=True)
    for abandoned in base.glob(".upload-*"):
        try:
            if time.time()-abandoned.stat().st_mtime>24*60*60:shutil.rmtree(abandoned,ignore_errors=True)
        except OSError:pass
    quota=int(os.getenv("EVOLVE_USER_DATASET_QUOTA_BYTES",str(20*1024*1024*1024)))
    current=sum(file.stat().st_size for folder in base.iterdir() if folder.is_dir() and not folder.name.startswith(".upload-")
                for file in folder.rglob("*") if file.is_file())
    staging=base/(".upload-"+uuid.uuid4().hex);staging.mkdir()
    final=base/uuid.uuid4().hex
    archive_path=staging/"upload.zip"; written=0
    try:
        with archive_path.open("wb") as target:
            while chunk:=stream.read(1024*1024):
                written+=len(chunk)
                if written>upload_limit:raise ValueError(f"ZIP exceeds {upload_limit // (1024*1024)} MiB upload limit")
                target.write(chunk)
        try:archive=zipfile.ZipFile(archive_path)
        except zipfile.BadZipFile as exc:raise ValueError("Uploaded file is not a valid ZIP archive") from exc
        with archive:
            members=_safe_members(archive)
            for entry,name in members:
                target=(staging/"content"/Path(*PurePosixPath(name).parts)).resolve()
                root=(staging/"content").resolve()
                if root not in target.parents:raise ValueError("ZIP contains an unsafe path")
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(entry) as src,target.open("xb") as dst:shutil.copyfileobj(src,dst,1024*1024)
        content=staging/"content"
        # Permit a conventional single wrapper folder (dataset-name/class-name/...)
        candidates=[content]
        children=[p for p in content.iterdir() if p.is_dir()]
        files=[p for p in content.iterdir() if p.is_file()]
        if len(children)==1 and not files:candidates.append(children[0])
        candidates=[candidate for candidate in candidates if candidate.is_dir() and any(p.is_dir() for p in candidate.iterdir())]
        if not candidates:raise ValueError("Expected class folders directly in the ZIP, or under train/validation/test folders")
        reports=[]
        for candidate in candidates:
            try:reports.append((candidate,inspect_image_folder(candidate)))
            except ValueError:continue
        if not reports:raise ValueError("Expected class folders directly in the ZIP, or under train/validation/test folders")
        dataset_root,report=max(reports,key=lambda item:(item[1]["validation_status"]=="valid",item[1]["num_classes"]))
        partition_names={"train","validation","val","test"}
        present={child.name.lower() for child in dataset_root.iterdir() if child.is_dir()} & partition_names
        if present and present!={"train","validation","test"} and present!={"train","val","test"}:
            # Accept validation and val independently, but require all three roles.
            roles={"train" if name=="train" else "validation" if name in {"validation","val"} else "test" for name in present}
            if roles!={"train","validation","test"}:
                raise ValueError("Provide all three split folders (train, validation, test), or put class folders directly at the ZIP root")
        if report["validation_status"]!="valid":
            raise ValueError({"message":"Dataset failed image-folder validation","report":report})
        report["name"]=display_name
        report=compact_dataset_metadata(report)
        if current+int(report.get("size_bytes",0))>quota:
            raise ValueError(f"Per-user uploaded dataset storage quota ({quota // (1024*1024)} MiB) would be exceeded")
        relative=dataset_root.relative_to(content)
        final_data=final/"dataset"
        if relative.parts:shutil.move(str(dataset_root),str(final_data))
        else:shutil.move(str(content),str(final_data))
        shutil.rmtree(staging,ignore_errors=True)
        return final_data,report,written
    except Exception:
        shutil.rmtree(staging,ignore_errors=True);shutil.rmtree(final,ignore_errors=True)
        raise
