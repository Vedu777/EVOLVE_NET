"""Single-objective elitist genetic search over serializable architecture genomes."""
import math
import random
import time
from .generator import RandomGenerator, mutate, crossover, generator_operator_options
from .fitness import validation_accuracy_fitness
from .genome import Genome
from .search import SearchAlgorithm
from .selection import ScalarSelection


class GeneticAlgorithm(SearchAlgorithm):
    name = "genetic_algorithm"
    def __init__(self, generator: RandomGenerator, evaluator, population_size=8,
                 mutation_rate=.3, crossover_rate=.7, elite_size=1, seed=0,
                 selection="tournament", tournament_size=3, evaluation_budget=None,
                 target_accuracy=None, time_budget_seconds=None, constraints=None,
                 fitness_function=validation_accuracy_fitness):
        if population_size < 2: raise ValueError("population_size must be at least 2")
        if not 0 <= mutation_rate <= 1 or not 0 <= crossover_rate <= 1: raise ValueError("Rates must be in [0,1]")
        if not 1 <= elite_size < population_size: raise ValueError("elite_size must be in [1,population_size)")
        if selection not in ("tournament", "rank"): raise ValueError("selection must be tournament or rank")
        if tournament_size < 2: raise ValueError("tournament_size must be at least 2")
        if evaluation_budget is not None and evaluation_budget < 1: raise ValueError("evaluation_budget must be positive")
        if target_accuracy is not None and not 0 <= target_accuracy <= 1: raise ValueError("target_accuracy must be in [0,1]")
        if time_budget_seconds is not None and time_budget_seconds <= 0: raise ValueError("time_budget_seconds must be positive")
        self.generator, self.evaluator=generator, evaluator
        self.population_size, self.mutation_rate, self.crossover_rate=population_size, mutation_rate, crossover_rate
        self.elite_size, self.rng=elite_size, random.Random(seed)
        self.selection, self.tournament_size=selection, tournament_size
        self.evaluation_budget, self.target_accuracy= evaluation_budget, target_accuracy
        self.time_budget_seconds=time_budget_seconds
        self.constraints=constraints or {}
        self.fitness_function=fitness_function
        self.selection_policy=ScalarSelection(selection,tournament_size)
        self._pending_partial_restart=0
        self.intervention_events=[]

    def schedule_partial_restart(self,count=1):
        count=int(count)
        if count<1: raise ValueError("partial restart count must be positive")
        self._pending_partial_restart=min(self.population_size-self.elite_size,
            self._pending_partial_restart+count)

    def adjust_mutation_rate(self,delta,*,minimum=0.0,maximum=1.0):
        before=float(self.mutation_rate)
        self.mutation_rate=min(float(maximum),max(float(minimum),before+float(delta)))
        return {"before":before,"after":float(self.mutation_rate)}

    def seed_evaluations(self, records):
        """Count candidates measured by an earlier run toward the budget without training them."""
        limit=None if self.evaluation_budget is None else max(0,self.evaluation_budget-1)
        self._seeded=list(records)[:limit]

    def run(self, generations=3, population=None, generation_callback=None):
        if generations < 1: raise ValueError("generations must be positive")
        start=time.monotonic(); population=population or self.generator.population(self.population_size)
        scores={}; genomes={}; lineage={}; history=[]; evaluation_count=0; stop_reason="max_generations"

        seeded=[]
        for record in getattr(self,"_seeded",[]):
            genome=Genome.from_dict(record["genome"])
            try: value=float(self.fitness_function(record["metrics"]))
            except Exception as exc:
                scores[genome.architecture_id]=(float("-inf"), {"status":"failed","error":f"{type(exc).__name__}: {exc}"})
            else:
                scores[genome.architecture_id]=(value, record["metrics"]); seeded.append((value,genome))
            genomes[genome.architecture_id]=genome; evaluation_count+=1
        if seeded:
            # The best earlier designs join the first generation so the search builds on them.
            keep=[genome for _,genome in sorted(seeded,key=lambda item:item[0],reverse=True)[:max(1,self.population_size//2)]]
            kept={genome.architecture_id for genome in keep}
            population=(keep+[item for item in population if item.architecture_id not in kept])[:self.population_size]

        def time_expired():
            return self.time_budget_seconds is not None and time.monotonic()-start >= self.time_budget_seconds

        def status(payload):
            return payload.get("status", "completed") if isinstance(payload, dict) else "completed"

        def score(genome):
            nonlocal evaluation_count
            architecture_id=genome.architecture_id; genomes[architecture_id]=genome
            if architecture_id in scores: return scores[architecture_id][0]
            if ((self.evaluation_budget is not None and evaluation_count >= self.evaluation_budget)
                    or (evaluation_count > 0 and time_expired())):
                scores[architecture_id]=(float("-inf"), {"status":"not_evaluated", "error":"Search budget exhausted"})
                return scores[architecture_id][0]
            evaluation_count += 1
            try:
                result=self.evaluator(genome)
                value=self.fitness_function(result)
                if not math.isfinite(value): raise ValueError("Fitness must be finite for a successful candidate")
                scores[architecture_id]=(float(value), result)
            except Exception as exc:
                scores[architecture_id]=(float("-inf"), {"status":"failed", "error":f"{type(exc).__name__}: {exc}"})
            return scores[architecture_id][0]

        def select_parent(ranked):
            eligible=[item for item in ranked if math.isfinite(score(item))]
            if not eligible: return ranked[0]
            return self.selection_policy.select(eligible,1,rng=self.rng,fitness=score,
                replacement=True)[0]

        for generation in range(generations):
            generation_start=time.monotonic()
            ranked=sorted(population, key=score, reverse=True)
            values=[score(item) for item in ranked]
            finite=[value for value in values if math.isfinite(value)]
            if not finite:
                if evaluation_count == 0:
                    raise RuntimeError("Search budget expired before any candidate could be evaluated")
                if all(payload.get("status") == "failed" for _, payload in scores.values()):
                    raise RuntimeError(f"All {evaluation_count} candidate evaluations failed; stopping Genetic Algorithm gracefully")
                raise RuntimeError("No candidate succeeded before the search budget was exhausted")
            best=ranked[0]
            failed=sum(status(scores[item.architecture_id][1]) == "failed" for item in ranked)
            row={"generation":generation, "evaluations":evaluation_count,
                 "best_fitness":values[0], "mean_fitness":sum(finite)/len(finite),
                 "best_architecture_id":best.architecture_id,
                 "diversity":len({item.architecture_id for item in population})/len(population),
                 "valid_candidates":len(finite), "failed_candidates":failed,
                 "generation_seconds":time.monotonic()-generation_start,
                 "population":[{"architecture_id":item.architecture_id,
                    "evaluation_status":status(scores[item.architecture_id][1]),
                    **lineage.get(item.architecture_id, {"parents":[], "operators":["random_initialization"]})}
                    for item in population]}
            history.append(row)
            if generation_callback: generation_callback(row, best)
            if self.target_accuracy is not None and values[0] >= self.target_accuracy:
                stop_reason="target_accuracy"; break
            if generation == generations-1: break
            if (self.evaluation_budget is not None and evaluation_count >= self.evaluation_budget) or time_expired():
                stop_reason="evaluation_budget" if self.evaluation_budget is not None and evaluation_count >= self.evaluation_budget else "time_budget"
                break
            survivors=self.selection_policy.select(ranked,self.elite_size,rng=self.rng,
                fitness=score,replacement=False)
            next_population=[item.clone() for item in survivors]
            next_lineage={item.architecture_id:lineage.get(item.architecture_id,
                {"parents":[], "operators":["elitism"]}) for item in next_population}
            attempts=0
            while len(next_population) < self.population_size and attempts < self.population_size*20:
                attempts += 1
                left, right=select_parent(ranked), select_parent(ranked)
                child=crossover(left,right,self.rng,**self.constraints) if self.rng.random() < self.crossover_rate else left.clone()
                operators=["crossover"] if child.architecture_id != left.architecture_id else ["parent_clone"]
                if self.rng.random() < self.mutation_rate:
                    mutated=mutate(child,self.rng,**self.constraints,
                                   **generator_operator_options(self.generator))
                    if mutated.architecture_id != child.architecture_id: operators.append("mutation")
                    child=mutated
                if child.architecture_id in scores and child.architecture_id not in {item.architecture_id for item in next_population} and self.mutation_rate > 0:
                    mutated=mutate(child,self.rng,**self.constraints,
                                   **generator_operator_options(self.generator))
                    if mutated.architecture_id != child.architecture_id:
                        child=mutated
                        if "mutation" not in operators: operators.append("mutation")
                if child.architecture_id not in {item.architecture_id for item in next_population}:
                    lineage[child.architecture_id]={"parents":[left.architecture_id,right.architecture_id],"operators":operators}
                    next_lineage[child.architecture_id]=lineage[child.architecture_id]
                    next_population.append(child)
            if len(next_population) < self.population_size:
                # Finite search spaces may not contain enough unique candidates; fill without hanging.
                next_population.extend(item.clone() for item in ranked[:self.population_size-len(next_population)])
            if self._pending_partial_restart:
                requested=self._pending_partial_restart
                replaceable=max(0,len(next_population)-self.elite_size)
                count=min(requested,replaceable)
                inserted=[]
                occupied={item.architecture_id for item in next_population[:self.elite_size]}
                for _ in range(count*20):
                    if len(inserted)>=count: break
                    genome=self.generator.generate()
                    if genome.architecture_id in occupied: continue
                    occupied.add(genome.architecture_id); inserted.append(genome)
                for offset,genome in enumerate(inserted):
                    index=len(next_population)-1-offset
                    next_population[index]=genome
                    next_lineage[genome.architecture_id]={"parents":[],"operators":["search_doctor_partial_restart"]}
                    lineage[genome.architecture_id]=next_lineage[genome.architecture_id]
                self.intervention_events.append({"action":"partial_restart","requested":requested,
                    "applied":len(inserted),"preserved_elites":self.elite_size})
                self._pending_partial_restart=0
            population=next_population[:self.population_size]
            lineage.update(next_lineage)

        successful=[(value, architecture_id) for architecture_id,(value,payload) in scores.items()
                    if math.isfinite(value) and status(payload) == "completed"]
        if not successful: raise RuntimeError("No successfully evaluated architecture is available")
        best_value,best_id=max(successful)
        result = {"algorithm":self.name, "best_genome":genomes[best_id].clone(), "best_fitness":best_value,
                "best_result":scores[best_id][1], "history":history,
                "evaluation_count":evaluation_count, "termination_reason":stop_reason,
                "lineage":lineage, "genomes":{key:genome.to_dict() for key,genome in genomes.items()},
                "results":{key:{"fitness":value,"result":payload}
                    for key,(value,payload) in scores.items()}}
        self._last_state = {"algorithm": self.name, "iteration": len(history),
            "evaluated_candidates": evaluation_count,
            "evaluation_budget": self.evaluation_budget,
            "budget_remaining": None if self.evaluation_budget is None else max(0,self.evaluation_budget-evaluation_count),
            "search_duration_seconds": time.monotonic()-start,
            "candidate_failures": sum(1 for _,payload in scores.values() if status(payload)=="failed"),
            "termination_status": stop_reason, "best_candidate": best_id,
            "candidate_pool": [item.architecture_id for item in population]}
        result["search_state"] = self._last_state
        result["search_duration_seconds"] = self._last_state["search_duration_seconds"]
        return result

    def get_search_state(self):
        return getattr(self, "_last_state", {"algorithm":self.name,
            "evaluated_candidates":0,"evaluation_budget":self.evaluation_budget,
            "budget_remaining":self.evaluation_budget,"candidate_failures":0,
            "termination_status":"not_started","candidate_pool":[]})
