"""Download official Fashion-MNIST and CIFAR-10 archives with checksum verification."""
import argparse
import hashlib
from pathlib import Path
import urllib.request


SOURCES={
    "fashion-train-images-idx3-ubyte.gz":("https://github.com/zalandoresearch/fashion-mnist/raw/refs/heads/master/data/fashion/train-images-idx3-ubyte.gz","8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
    "fashion-train-labels-idx1-ubyte.gz":("https://github.com/zalandoresearch/fashion-mnist/raw/refs/heads/master/data/fashion/train-labels-idx1-ubyte.gz","25c81989df183df01b3e8a0aad5dffbe"),
    "fashion-t10k-images-idx3-ubyte.gz":("https://github.com/zalandoresearch/fashion-mnist/raw/refs/heads/master/data/fashion/t10k-images-idx3-ubyte.gz","bef4ecab320f06d8554ea6380940ec79"),
    "fashion-t10k-labels-idx1-ubyte.gz":("https://github.com/zalandoresearch/fashion-mnist/raw/refs/heads/master/data/fashion/t10k-labels-idx1-ubyte.gz","bb300cfdad3c16e7a12a480ee83cd310"),
    "cifar-10-python.tar.gz":("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz","c58f30108f718f92721af3b95e74349a"),
}


def _md5(path):
    digest=hashlib.md5()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def download_all(destination="datasets/downloads"):
    destination=Path(destination); destination.mkdir(parents=True,exist_ok=True)
    result={}
    for filename,(url,expected) in SOURCES.items():
        target=destination/filename
        if target.is_file() and _md5(target)==expected:
            result[filename]={"status":"verified_existing","bytes":target.stat().st_size,"md5":expected}
            continue
        temporary=target.with_name(target.name+".download")
        digest=hashlib.md5(); total=0
        request=urllib.request.Request(url,headers={"User-Agent":"EVOLVE-NET reproducible data preparation/1.0"})
        with urllib.request.urlopen(request,timeout=60) as response, temporary.open("wb") as output:
            while True:
                block=response.read(1024*1024)
                if not block: break
                output.write(block); digest.update(block); total+=len(block)
                print(f"{filename}: {total/1024/1024:.1f} MiB",flush=True)
        actual=digest.hexdigest()
        if actual!=expected:
            temporary.unlink(missing_ok=True)
            raise ValueError(f"Checksum mismatch for {filename}: expected {expected}, received {actual}")
        temporary.replace(target)
        result[filename]={"status":"downloaded_and_verified","bytes":total,"md5":actual,"source":url}
        print(f"Verified {filename} ({total/1024/1024:.1f} MiB; MD5 {actual})",flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="datasets/downloads")
    args=parser.parse_args()
    for name,info in download_all(args.output).items(): print(name,info,flush=True)


if __name__=="__main__": main()
