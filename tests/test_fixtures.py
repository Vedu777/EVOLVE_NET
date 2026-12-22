from backend.app.nas.dataset_audit import inspect_image_folder
from tests.fixtures.image_folder import CLASSES, make_image_folder


def test_fixture_dataset_is_valid_and_deterministic(tmp_path):
    first = make_image_folder(tmp_path / "a")
    second = make_image_folder(tmp_path / "b")
    report = inspect_image_folder(first)
    assert report["validation_status"] == "valid"
    assert report["num_classes"] == len(CLASSES)
    assert report["num_samples"] == 48
    assert (first / "circle" / "000.png").read_bytes() == (second / "circle" / "000.png").read_bytes()
