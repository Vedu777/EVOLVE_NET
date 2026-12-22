import torch
from torch import nn

from backend.app.nas.review import build_review, classification_report, grad_cam, select_mistakes


def test_confusion_matrix_and_scores_match_hand_computation():
    labels = [0, 0, 0, 1, 1]
    predictions = [0, 0, 1, 1, 0]
    report = classification_report(labels, predictions, ["cat", "dog", "owl"])
    assert report["confusion_matrix"]["matrix"] == [[2, 1, 0], [1, 1, 0], [0, 0, 0]]
    cat, dog, owl = report["per_class"]
    assert (cat["precision"], cat["recall"], cat["support"]) == (2 / 3, 2 / 3, 3)
    assert (dog["precision"], dog["recall"], dog["f1"]) == (0.5, 0.5, 0.5)
    assert owl == {"class": "owl", "precision": None, "recall": None, "f1": None, "support": 0}
    assert report["macro_f1"] == (2 / 3 + 0.5) / 2


def test_mistakes_are_deterministic_and_most_confident_first():
    labels = torch.zeros(10, dtype=torch.long)
    probabilities = torch.tensor([[1 - p, p] for p in (.1, .9, .6, .8, .7, .95, .55, .65, .2, .75)])
    first = select_mistakes(labels, probabilities, limit=4, seed=3)
    assert first == select_mistakes(labels, probabilities, limit=4, seed=3)
    assert first[:2] == [5, 1] and len(set(first)) == 4 and not {0, 8} & set(first)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))

    def forward(self, x):
        return self.body(x)


def test_heat_map_range_and_skip_without_convolution():
    torch.manual_seed(0)
    model, image = Tiny(), torch.rand(3, 16, 16)
    with torch.no_grad():
        model.body[0].bias.fill_(1.0)  # keep activations positive so there is something to highlight
        model.body[-1].weight.fill_(1.0)
    heat = grad_cam(model, image, 1)
    assert heat.shape == (16, 16) and 0 <= float(heat.min()) and float(heat.max()) <= 1
    assert torch.equal(heat, grad_cam(model, image, 1))
    assert grad_cam(nn.Sequential(nn.Flatten(), nn.Linear(768, 2)), image, 0) is None


def test_review_writes_listed_files(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    dataset = [(torch.rand(3, 16, 16), torch.tensor(0)) for _ in range(3)]
    probabilities = torch.tensor([[.2, .8], [.9, .1], [.4, .6]])
    review = build_review(model, dataset, torch.zeros(3, dtype=torch.long), probabilities, ["a", "b"], tmp_path)
    assert review["mistake_count"] == 2
    assert all((tmp_path / name).is_file() for name in review["files"])
    assert [row["predicted"] for row in review["wrong_predictions"]] == ["b", "b"]
