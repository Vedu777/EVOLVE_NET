"""Convert verified official Fashion-MNIST and CIFAR-10 archives to class folders."""
import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import pickle
import struct
import tarfile

from PIL import Image


FASHION_FILES={
    "train-images-idx3-ubyte.gz":"8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz":"25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz":"bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz":"bb300cfdad3c16e7a12a480ee83cd310",
}
CIFAR_FILE="cifar-10-python.tar.gz"
CIFAR_MD5="c58f30108f718f92721af3b95e74349a"
FASHION_LABELS=("t-shirt_top","trouser","pullover","dress","coat","sandal","shirt","sneaker","bag","ankle_boot")
SOURCE_URLS={"fashion_mnist":"https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion",
             "cifar10":"https://www.cs.toronto.edu/~kriz/cifar.html"}


def md5(path):
    digest=hashlib.md5()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def verify_sources(download_dir):
    download_dir=Path(download_dir)
    expected={f"fashion-{name}":checksum for name,checksum in FASHION_FILES.items()}
    expected[CIFAR_FILE]=CIFAR_MD5
    missing=[]
    for name,checksum in expected.items():
        path=download_dir/name
        if not path.is_file(): missing.append(name); continue
        actual=md5(path)
        if actual.lower()!=checksum: raise ValueError(f"Checksum mismatch for {path}: {actual}")
    if missing: raise FileNotFoundError(f"Missing dataset archives under {download_dir}: {', '.join(missing)}")
    return expected


def _fashion_split(images_path,labels_path,destination):
    destination=Path(destination); destination.mkdir(parents=True,exist_ok=True)
    with gzip.open(images_path,"rb") as image_stream, gzip.open(labels_path,"rb") as label_stream:
        image_header=image_stream.read(16); label_header=label_stream.read(8)
        image_magic,count,rows,cols=struct.unpack(">IIII",image_header)
        label_magic,label_count=struct.unpack(">II",label_header)
        if image_magic!=2051 or label_magic!=2049 or count!=label_count:
            raise ValueError(f"Invalid Fashion-MNIST IDX headers in {images_path.name}")
        counts=[0]*10
        for index in range(count):
            raw_label=label_stream.read(1)
            pixels=image_stream.read(rows*cols)
            if len(raw_label)!=1 or len(pixels)!=rows*cols: raise ValueError("Truncated Fashion-MNIST IDX archive")
            label=raw_label[0]
            if label>=10: raise ValueError(f"Unexpected Fashion-MNIST label {label}")
            class_dir=destination/FASHION_LABELS[label]; class_dir.mkdir(parents=True,exist_ok=True)
            Image.frombytes("L",(cols,rows),pixels).save(class_dir/f"{index:05d}.png",optimize=True)
            counts[label]+=1
    return {FASHION_LABELS[index]:value for index,value in enumerate(counts)}


def _cifar_batch(fileobj,destination,offset):
    batch=pickle.load(fileobj,encoding="bytes")
    labels=batch.get(b"labels") or batch.get(b"fine_labels")
    data=batch[b"data"]
    if len(labels)!=len(data): raise ValueError("CIFAR-10 batch labels and images differ in length")
    label_names=[name.decode("utf-8") if isinstance(name,bytes) else str(name)
                 for name in batch.get(b"label_names",[])]
    if not label_names: label_names=["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
    counts={name:0 for name in label_names}
    for index,(label,planes) in enumerate(zip(labels,data)):
        name=label_names[int(label)]; class_dir=destination/name; class_dir.mkdir(parents=True,exist_ok=True)
        channels=[Image.frombytes("L",(32,32),bytes(planes[channel*1024:(channel+1)*1024]))
                  for channel in range(3)]
        Image.merge("RGB",channels).save(class_dir/f"{offset+index:05d}.png",optimize=True)
        counts[name]+=1
    return counts


def _extract_cifar(archive_path,train_dir,test_dir):
    train_dir=Path(train_dir); test_dir=Path(test_dir)
    train_dir.mkdir(parents=True,exist_ok=True); test_dir.mkdir(parents=True,exist_ok=True)
    train_counts={}; offset=0
    with tarfile.open(archive_path,"r:gz") as archive:
        members={Path(member.name).name:member for member in archive.getmembers() if member.isfile()}
        for batch_index in range(1,6):
            name=f"data_batch_{batch_index}"
            stream=archive.extractfile(members.get(name))
            if stream is None: raise ValueError(f"CIFAR-10 archive is missing {name}")
            counts=_cifar_batch(stream,train_dir,offset)
            for label,count in counts.items(): train_counts[label]=train_counts.get(label,0)+count
            offset+=sum(counts.values())
            print(f"Converted CIFAR-10 {name}: {offset} training images",flush=True)
        stream=archive.extractfile(members.get("test_batch"))
        if stream is None: raise ValueError("CIFAR-10 archive is missing test_batch")
        test_counts=_cifar_batch(stream,test_dir,0)
    return train_counts,test_counts


def prepare_datasets(download_dir="datasets/downloads",root="datasets"):
    download_dir=Path(download_dir); root=Path(root)
    hashes=verify_sources(download_dir)
    fashion_train=_fashion_split(download_dir/"fashion-train-images-idx3-ubyte.gz",
        download_dir/"fashion-train-labels-idx1-ubyte.gz",root/"fashion-mnist-folder")
    fashion_test=_fashion_split(download_dir/"fashion-t10k-images-idx3-ubyte.gz",
        download_dir/"fashion-t10k-labels-idx1-ubyte.gz",root/"fashion-mnist-test-folder")
    cifar_train,cifar_test=_extract_cifar(download_dir/CIFAR_FILE,
        root/"cifar10-folder",root/"cifar10-test-folder")
    manifest={"schema_version":"1.0","prepared_at":datetime.now(timezone.utc).isoformat(),
        "sources":{name:{"md5":checksum,"file":str((download_dir/name).resolve()),
            "source_url":(SOURCE_URLS["cifar10"] if name==CIFAR_FILE else SOURCE_URLS["fashion_mnist"])}
                   for name,checksum in hashes.items()},
        "datasets":{"fashion_mnist":{"train_count":sum(fashion_train.values()),
            "test_count":sum(fashion_test.values()),"train_class_counts":fashion_train,
            "test_class_counts":fashion_test,"train_folder":str((root/"fashion-mnist-folder").resolve()),
            "test_folder":str((root/"fashion-mnist-test-folder").resolve())},
            "cifar10":{"train_count":sum(cifar_train.values()),"test_count":sum(cifar_test.values()),
            "train_class_counts":cifar_train,"test_class_counts":cifar_test,
            "train_folder":str((root/"cifar10-folder").resolve()),
            "test_folder":str((root/"cifar10-test-folder").resolve())}}}
    manifest_path=root/"phase3_dataset_sources.json"
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir",default="datasets/downloads")
    parser.add_argument("--root",default="datasets")
    args=parser.parse_args()
    print(json.dumps(prepare_datasets(args.download_dir,args.root),indent=2))


if __name__=="__main__": main()
