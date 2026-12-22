import io
import zipfile

import pytest
from PIL import Image

from backend.app.nas.dataset_upload import store_uploaded_zip


def make_archive(entries):
    data=io.BytesIO()
    with zipfile.ZipFile(data,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,value in entries.items():archive.writestr(name,value)
    data.seek(0)
    return data


def png(color):
    data=io.BytesIO();Image.new("RGB",(12,12),color).save(data,format="PNG");return data.getvalue()


def test_upload_extracts_and_audits_class_folders(tmp_path):
    archive=make_archive({f"wildlife/{label}/{i}.png":png(color) for label,color in (("bird",(20,40,60)),("cat",(80,90,100))) for i in range(3)})
    path,metadata,size=store_uploaded_zip(archive,"user-a","demo",tmp_path)
    assert path.is_dir()
    assert metadata["validation_status"]=="valid"
    assert metadata["num_samples"]==6
    assert metadata["classes"]==["bird","cat"]
    assert size>0


def test_upload_rejects_traversal_and_cleans_staging(tmp_path):
    archive=make_archive({"../escape.png":png((1,2,3))})
    with pytest.raises(ValueError,match="unsafe path"):
        store_uploaded_zip(archive,"user-a","bad",tmp_path)
    assert not (tmp_path.parent/"escape.png").exists()
    assert list(tmp_path.rglob(".upload-*"))==[]


def test_upload_rejects_non_zip_bytes(tmp_path):
    with pytest.raises(ValueError,match="not a valid ZIP"):
        store_uploaded_zip(io.BytesIO(b"plain text"),"user-a","bad",tmp_path)


def test_upload_rejects_corrupt_image(tmp_path):
    entries={f"{label}/{i}.png":png((i,20,30)) for label in ("a","b") for i in range(3)}
    entries["a/broken.png"]=b"not an image"
    with pytest.raises(ValueError,match="failed image-folder validation"):
        store_uploaded_zip(make_archive(entries),"user-a","bad",tmp_path)


def test_upload_rejects_upload_and_expansion_limits(tmp_path,monkeypatch):
    archive=make_archive({f"{label}/{i}.png":png((i,20,30)) for label in ("a","b") for i in range(3)})
    monkeypatch.setenv("EVOLVE_DATASET_UPLOAD_MAX_BYTES","5")
    with pytest.raises(ValueError,match="upload limit"):
        store_uploaded_zip(archive,"user-a","large",tmp_path)
    monkeypatch.setenv("EVOLVE_DATASET_UPLOAD_MAX_BYTES","100000")
    monkeypatch.setenv("EVOLVE_DATASET_EXTRACT_MAX_BYTES","10")
    with pytest.raises(ValueError,match="Expanded dataset exceeds"):
        store_uploaded_zip(make_archive({"a/1.png":png((1,2,3))}),"user-a","expanded",tmp_path)


def test_splits_are_seeded_and_non_stratified_is_available():
    import torch
    from torch.utils.data import TensorDataset
    from backend.app.nas.data import split_indices
    labels=torch.tensor([0]*8+[1]*8)
    dataset=TensorDataset(torch.zeros((16,1)),labels)
    first=split_indices(dataset,.25,.25,seed=17)
    second=split_indices(dataset,.25,.25,seed=17)
    assert first==second
    assert tuple(map(len,first))==(8,4,4)
    assert split_indices(dataset,.25,.25,seed=17,stratified=False)==split_indices(dataset,.25,.25,seed=17,stratified=False)
