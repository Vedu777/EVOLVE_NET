import io
import zipfile
from fastapi import Request

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api.app import app
from backend.app.api.security import current_user
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord


def make_zip():
    data=io.BytesIO()
    with zipfile.ZipFile(data,"w",zipfile.ZIP_DEFLATED) as archive:
        for label,color in (("left",(80,20,10)),("right",(10,30,90))):
            for i in range(3):
                image=io.BytesIO();Image.new("RGB",(16,16),color).save(image,format="PNG")
                archive.writestr(f"tiny/{label}/{i}.png",image.getvalue())
    data.seek(0);return data


def test_uploaded_dataset_is_private_and_owner_can_rename_delete(tmp_path,monkeypatch):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_USER_DATASET_ROOT",str(tmp_path/"uploads"))
    async def identify_user(request:Request):
        return {"sub":request.headers["authorization"].removeprefix("Bearer "),"auth_method":"test"}
    app.dependency_overrides[current_user]=identify_user
    client=TestClient(app);a={"Authorization":"Bearer user-a"};b={"Authorization":"Bearer user-b"}
    dataset_id=None
    try:
        uploaded=client.post("/api/v1/datasets/upload?name=Private%20tiny",headers=a,files={"file":("tiny.zip",make_zip(),"application/zip")})
        assert uploaded.status_code==201,uploaded.text
        dataset_id=uploaded.json()["id"]
        assert "path" not in uploaded.json()
        assert str(tmp_path).lower() not in uploaded.text.lower()
        assert client.get("/api/v1/datasets",headers=b).json()["items"]==[]
        assert client.get(f"/api/v1/datasets/{dataset_id}",headers=b).status_code==404
        renamed=client.put(f"/api/v1/datasets/{dataset_id}",headers=a,json={"name":"Renamed"})
        assert renamed.status_code==200 and renamed.json()["name"]=="Renamed"
        assert client.delete(f"/api/v1/datasets/{dataset_id}",headers=b).status_code==404
        saved=ExperimentRecord(owner_id="user-a",dataset_id=dataset_id,name="uses uploaded data",algorithm="random_search",status="failed",config_json={},progress_json={})
        with SessionLocal() as session:session.add(saved);session.commit();saved_id=saved.id
        assert client.delete(f"/api/v1/datasets/{dataset_id}",headers=a).status_code==409
        with SessionLocal() as session:session.query(ExperimentRecord).filter_by(id=saved_id).delete();session.commit()
        assert client.delete(f"/api/v1/datasets/{dataset_id}",headers=a).status_code==204
        assert client.get(f"/api/v1/datasets/{dataset_id}",headers=a).status_code==404
    finally:
        app.dependency_overrides.pop(current_user,None)
        if dataset_id:
            with SessionLocal() as session:
                session.query(ExperimentRecord).filter_by(dataset_id=dataset_id).delete()
                session.query(DatasetRecord).filter_by(id=dataset_id).delete()
                session.commit()
