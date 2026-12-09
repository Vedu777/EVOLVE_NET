"""Download and verify the AIDERv2 official image-folder partitions from Zenodo."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

FILES={
    "Train.zip":{"md5":"25d0357a1d3c378fbbeb1a9c543d5a45","folder":"Train"},
    "Val.zip":{"md5":"8fb4daca73b8ffb9c745a4dea721d08f","folder":"Val"},
    "Test.zip":{"md5":"30d338e94dd0fbcc55ca67315981a900","folder":"Test"},
}
BASE="https://zenodo.org/records/10891054/files/"


def file_md5(path):
    digest=hashlib.md5()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def safe_extract(archive,destination):
    destination=Path(destination).resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            rel=PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts:raise ValueError(f"Unsafe path in dataset archive: {info.filename}")
            target=(destination/Path(*rel.parts)).resolve()
            if destination not in target.parents and target!=destination:raise ValueError("Archive path escapes destination")
            mode=(info.external_attr>>16)&0o170000
            if mode==0o120000:raise ValueError("Symlinks are not allowed in the dataset archive")
        zf.extractall(destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="datasets/aiderv2")
    parser.add_argument("--splits",nargs="+",choices=("train","validation","test"),default=("train","validation","test"))
    args=parser.parse_args();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    requested={"train":"Train.zip","validation":"Val.zip","test":"Test.zip"}
    for split in args.splits:
        filename=requested[split];entry=FILES[filename];archive=out/filename
        if not archive.exists() or file_md5(archive)!=entry["md5"]:
            partial=archive.with_suffix(archive.suffix+".part")
            request=urllib.request.Request(BASE+filename+"?download=1",headers={"User-Agent":"EVOLVE-NET dataset-preparation/1.0"})
            with urllib.request.urlopen(request,timeout=60) as response,partial.open("wb") as target:
                shutil.copyfileobj(response,target,length=1024*1024)
            if file_md5(partial)!=entry["md5"]:
                partial.unlink(missing_ok=True);raise RuntimeError(f"MD5 check failed for {filename}")
            partial.replace(archive)
        if file_md5(archive)!=entry["md5"]:raise RuntimeError(f"Cached archive checksum mismatch: {archive}")
        target=out/entry["folder"]
        marker=target/".extracted"
        if not marker.exists():
            target.mkdir(parents=True,exist_ok=True);safe_extract(archive,target)
        # Zenodo ZIPs contain one redundant directory named after the split.
        # Flatten it so the resulting layout is root/Train/class/image.jpg.
        nested=target/entry["folder"]
        if nested.is_dir():
            for child in nested.iterdir():
                destination=target/child.name
                if destination.exists():raise RuntimeError(f"Refusing to overwrite extracted dataset path: {destination}")
                child.replace(destination)
            nested.rmdir()
        if not marker.exists():marker.write_text(f"md5={entry['md5']}\nsource={BASE+filename}\n",encoding="utf-8")
        print(f"{split}: archive verified ({archive.stat().st_size} bytes), extracted to {target}")
    print(f"Dataset root: {out}")
    print("Source: https://zenodo.org/records/10891054 (AIDERv2; cite DOI 10.5281/zenodo.10891054)")


if __name__=="__main__":main()
