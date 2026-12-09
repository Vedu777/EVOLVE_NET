"""Independent diagnostics and explicitly opt-in, non-destructive interventions."""
from dataclasses import asdict, dataclass, field


@dataclass
class DoctorConfig:
    stagnation_evaluations: int = 8
    low_diversity_threshold: float = 0.25
    invalid_ratio_threshold: float = 0.25
    failure_ratio_threshold: float = 0.25
    expensive_evaluation_seconds: float = 30.0
    poor_improvement_budget_fraction: float = 0.5
    poor_improvement_absolute: float = 0.01
    instability_variance_threshold: float = 0.2
    automatic_mode: bool = False


@dataclass
class Diagnostic:
    experiment_id: str | None
    algorithm: str
    issue: str
    severity: str
    evidence: dict
    explanation: str
    recommendation: str
    expected_benefit: str
    potential_risk: str
    intervention: dict | None = None

    def to_dict(self): return asdict(self)


class SearchDoctor:
    """Diagnose search health; strategy choice remains the controller's job."""
    def __init__(self, config: DoctorConfig | None = None):
        self.config = config or DoctorConfig()
        self.history = []
        self.interventions = []

    def diagnose(self, state, evaluations, *, experiment_id=None, algorithm=None):
        data = state.to_dict() if hasattr(state, "to_dict") else dict(state or {})
        rows = list(evaluations or [])
        algo = algorithm or data.get("algorithm", "unknown")
        diagnostics = []
        def add(issue, severity, evidence, explanation, recommendation, benefit, risk):
            diagnostics.append(Diagnostic(experiment_id, algo, issue, severity, evidence,
                                          explanation, recommendation, benefit, risk))
        stagnant = int(data.get("evaluations_since_improvement", 0))
        if stagnant >= self.config.stagnation_evaluations:
            add("stagnation", "warning", {"evaluations_since_improvement": stagnant,
                 "threshold": self.config.stagnation_evaluations},
                "The recorded best score has not improved for the configured evaluation window.",
                "Review recent progress; consider a controller decision or partial restart.",
                "May recover progress while preserving the best candidate and history.",
                "A restart can spend remaining budget without improving the result.")
        diversity = float(data.get("unique_genome_ratio", 1.0))
        if len(rows) > 1 and diversity < self.config.low_diversity_threshold:
            add("low_diversity", "warning", {"unique_genome_ratio": diversity,
                 "threshold": self.config.low_diversity_threshold},
                "Many evaluated candidates share the same architecture genome.",
                "Inject a small number of newly generated candidates or review mutation settings.",
                "Can broaden exploration.", "Injected candidates consume evaluation budget.")
        invalid = sum(r.get("status") in ("invalid", "infeasible") for r in rows)
        invalid_ratio = invalid / max(1, len(rows))
        if invalid_ratio >= self.config.invalid_ratio_threshold and invalid:
            add("invalid_candidates", "warning", {"count": invalid, "ratio": invalid_ratio,
                 "threshold": self.config.invalid_ratio_threshold},
                "A material share of candidates failed validity or feasibility checks.",
                "Review genome constraints and candidate generation operators.",
                "Can reduce wasted candidate evaluations.", "Overly tight constraints may reduce useful exploration.")
        failed = sum(r.get("status") == "failed" for r in rows)
        failure_ratio = failed / max(1, len(rows))
        if failure_ratio >= self.config.failure_ratio_threshold and failed:
            add("evaluation_failures", "error", {"count": failed, "ratio": failure_ratio,
                 "threshold": self.config.failure_ratio_threshold},
                "Candidate evaluation failures exceed the configured rate.",
                "Inspect evaluator errors and resource limits before increasing search volume.",
                "Can prevent repeated failed training runs.", "Stricter limits can exclude expensive but valid models.")
        average_cost=data.get("average_evaluation_cost_seconds")
        if isinstance(average_cost,(int,float)) and average_cost>=self.config.expensive_evaluation_seconds:
            add("excessive_evaluation_cost","warning",{"average_evaluation_cost_seconds":average_cost,
                "threshold_seconds":self.config.expensive_evaluation_seconds},
                "Completed candidate evaluations are taking longer than the configured cost threshold.",
                "Review model limits, batch/epoch settings, and target hardware throughput.",
                "Can lower experiment cost or reveal a hardware bottleneck.",
                "Reducing training effort can make candidate scores noisier.")
        utilization=float(data.get("budget_utilization",0.0))
        recent=data.get("recent_improvement")
        if (utilization>=self.config.poor_improvement_budget_fraction and
                isinstance(recent,(int,float)) and recent<self.config.poor_improvement_absolute):
            add("poor_improvement_per_budget","warning",{"budget_utilization":utilization,
                "recent_improvement":recent,"minimum_improvement":self.config.poor_improvement_absolute},
                "A substantial part of the evaluation budget has produced little measured improvement.",
                "Review the active strategy and remaining-budget plan; the controller may reconsider at its next checkpoint.",
                "Can avoid spending the whole budget on an unproductive phase.",
                "A short recent window can miss slow but useful progress.")
        variance=data.get("fitness_variance")
        if isinstance(variance,(int,float)) and variance>=self.config.instability_variance_threshold and len(successful_or_valid(rows))>=3:
            add("unstable_search_behavior","info",{"fitness_variance":variance,
                "threshold":self.config.instability_variance_threshold},
                "Candidate scores vary substantially within the completed candidate history.",
                "Check split consistency and consider repeating the evaluation before changing strategy.",
                "Can distinguish noisy evaluation from search failure.",
                "Score variance can also reflect useful architecture diversity.")
        resource_failures=[row.get("error") for row in rows if row.get("status")=="failed" and
            any(token in str(row.get("error","")).lower() for token in
                ("outofmemory","timeout","timed out","resource"))]
        if resource_failures:
            add("resource_instability","error",{"resource_failure_count":len(resource_failures),
                "examples":resource_failures[:3]},
                "One or more candidate failures mention a timeout or resource limit.",
                "Inspect the recorded failure details and hardware constraints before continuing.",
                "Can prevent repeated resource crashes.",
                "A lower resource cap may exclude otherwise valid candidates.")
        self.history.extend(diagnostics)
        return diagnostics

    def apply_intervention(self, diagnostic, *, action, search=None, generator=None,
                           parameters=None, preserve_best=True):
        """Execute a bounded intervention only in explicit automatic mode and log its outcome."""
        if not self.config.automatic_mode:
            raise RuntimeError("Automatic interventions are disabled; use recommendation-only mode")
        if action not in ("diversity_injection", "mutation_rate_adjustment", "partial_restart"):
            raise ValueError(f"Unsupported non-destructive intervention: {action}")
        parameters=dict(parameters or {})
        record = {"issue": diagnostic.issue, "action": action, "preserve_best": bool(preserve_best),
                  "status": "failed", "outcome": None,
                  "diagnostic_evidence":diagnostic.evidence}
        try:
            if action=="mutation_rate_adjustment":
                if search is None or not hasattr(search,"adjust_mutation_rate"):
                    raise ValueError("The active search does not support mutation-rate adjustment")
                delta=float(parameters.get("delta",.05))
                record["outcome"]=search.adjust_mutation_rate(delta,
                    minimum=float(parameters.get("minimum",.05)),
                    maximum=float(parameters.get("maximum",.8)))
            elif action=="diversity_injection":
                if generator is None or not hasattr(generator,"inject_candidates"):
                    raise ValueError("The active generator does not support diversity injection")
                count=max(1,min(4,int(parameters.get("count",1))))
                ids=generator.inject_candidates(count,exclude_ids=parameters.get("exclude_ids",()))
                record["outcome"]={"queued_candidate_count":len(ids),"candidate_ids":ids}
            elif action=="partial_restart":
                if search is None or not hasattr(search,"schedule_partial_restart"):
                    raise ValueError("The active search does not support a safe partial restart")
                count=max(1,min(4,int(parameters.get("count",1))))
                search.schedule_partial_restart(count)
                record["outcome"]={"scheduled_candidate_count":count,
                    "preserved_best_candidate":bool(preserve_best)}
            record["status"]="scheduled" if action=="partial_restart" else "applied"
        except Exception as exc:
            record["error"]=f"{type(exc).__name__}: {exc}"
        self.interventions.append(record)
        return record
