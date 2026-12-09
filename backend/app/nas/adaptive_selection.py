"""Initial-strategy selection with explicit manual and fallback provenance."""
from .meta_controller import baseline_recommendation


def select_initial_strategy(features, *, available_strategies, controller=None,
                            manual_strategy=None, allow_baseline_fallback=True):
    available = set(available_strategies)
    if manual_strategy is not None:
        if manual_strategy not in available:
            raise ValueError(f"Manually selected strategy {manual_strategy!r} is unavailable")
        return {"selected_strategy": manual_strategy, "selector": "manual",
                "overrode_recommendation": controller is not None}
    if controller is not None:
        try:
            decision = controller.recommend(features, available_strategies=available)
            decision["selector"] = "learned_meta_search"
            decision["overrode_recommendation"] = False
            return decision
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            if not allow_baseline_fallback:
                raise
    else:
        failure = "controller_not_configured"
    fallback = baseline_recommendation(features, available)
    fallback.update({"selector": "manual_baseline_fallback", "fallback_reason": failure,
                     "overrode_recommendation": False})
    return fallback
