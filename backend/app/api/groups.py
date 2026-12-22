"""Roll-up status and statistics for runs that differ only by seed."""
from statistics import mean, stdev

METRICS = ("validation_accuracy", "test_accuracy", "latency_median_seconds", "parameter_count",
           "model_size_bytes", "search_duration_seconds")


def run_measurements(result):
    result = result or {}
    test = result.get("final_test_metrics") or {}
    best = next((item.get("metrics") or {} for item in result.get("evaluations", [])
                 if item.get("architecture_id") == result.get("best_architecture_id")), {})
    return {"validation_accuracy": best.get("validation_accuracy", result.get("best_validation_accuracy")),
            "test_accuracy": test.get("accuracy"), "latency_median_seconds": test.get("latency_median_seconds"),
            "parameter_count": test.get("parameter_count"), "model_size_bytes": test.get("model_size_bytes"),
            "search_duration_seconds": result.get("search_duration_seconds")}


def aggregate(rows):
    """Mean and sample standard deviation over completed runs only."""
    summary = {}
    for name in METRICS:
        values = [row[name] for row in rows if isinstance(row.get(name), (int, float))]
        if values:
            summary[name] = {"mean": mean(values), "std": stdev(values) if len(values) > 1 else None,
                             "min": min(values), "max": max(values), "n": len(values)}
    return summary


def rollup(statuses):
    found = set(statuses)
    if found == {"queued"}:
        return "queued"
    if found & {"queued", "running", "cancel_requested"}:
        return "running"
    if found == {"completed"}:
        return "completed"
    if "completed" in found:
        return "partial"
    return "cancelled" if found == {"cancelled"} else "failed"
