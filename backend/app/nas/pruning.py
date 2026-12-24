"""Median stopping: give up early on a candidate that is clearly behind the ones before it."""
from statistics import median

MIN_EPOCH = 2
MIN_CANDIDATES = 3


def should_prune(epoch, accuracy, earlier_curves, *, min_epoch=MIN_EPOCH, min_candidates=MIN_CANDIDATES):
    """True when accuracy after ``epoch`` is below the median of earlier candidates at that epoch.

    ``earlier_curves`` holds one list of validation accuracies (one value per epoch) per earlier
    candidate. Nothing is pruned until enough of them have reached this epoch.
    """
    if epoch < min_epoch:
        return False
    peers = [curve[epoch - 1] for curve in earlier_curves if len(curve) >= epoch]
    return len(peers) >= min_candidates and accuracy < median(peers)
