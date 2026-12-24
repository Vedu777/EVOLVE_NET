"""Do search strategies differ? Compares only runs that share the settings that matter."""
from statistics import mean, stdev

# Two-sided 95% critical values of Student's t for 1 to 30 degrees of freedom.
T_95=(12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228,2.201,2.179,2.160,2.145,2.131,
      2.120,2.110,2.101,2.093,2.086,2.080,2.074,2.069,2.064,2.060,2.056,2.052,2.048,2.045,2.042)
MIN_FOR_INTERVAL=3
MIN_FOR_VERDICT=5
NO_DIFFERENCE="No clear difference with this much data"
# Runs are comparable only when all of these are equal.
MATCHED=(("evaluation_budget","evaluation budget"),("epochs","epochs"),("split_seed","data split seed"),
         ("input_height","image height"),("input_width","image width"),("max_batches","batch cap"),("batch_size","batch size"))


def interval(values):
    """Mean, sample standard deviation and 95% t-interval; the last two need enough runs."""
    n=len(values)
    result={"n":n,"mean":mean(values) if n else None,"std":stdev(values) if n>1 else None,"ci_low":None,"ci_high":None}
    if n>=MIN_FOR_INTERVAL:
        half=(T_95[n-2] if n-1<=len(T_95) else 1.96)*result["std"]/n**.5
        result.update(ci_low=result["mean"]-half,ci_high=result["mean"]+half)
    return result


def settings_of(config):
    values={key:config.get(key) for key,_ in MATCHED}
    if values["split_seed"] is None:values["split_seed"]=config.get("seed")
    return values


def strategy_of(run):
    config=run["config"]
    if config.get("adaptive_search"):return "adaptive"
    if config.get("use_meta_controller"):return "controller_choice"
    return config.get("algorithm") or run["algorithm"]


def verdict(a,b,first,second,matched):
    """A winner is named only with enough matched seeds and intervals that do not overlap."""
    if matched<MIN_FOR_VERDICT or first["ci_low"] is None or second["ci_low"] is None:return NO_DIFFERENCE
    if first["ci_low"]>second["ci_high"]:return f"{a.replace('_',' ')} scored higher than {b.replace('_',' ')}"
    if second["ci_low"]>first["ci_high"]:return f"{b.replace('_',' ')} scored higher than {a.replace('_',' ')}"
    return NO_DIFFERENCE


def compare_strategies(runs):
    """`runs`: dicts with id, algorithm, config, seed and test_accuracy, newest first."""
    groups,left_out={},[]
    for run in runs:
        if run["config"].get("resume_from"):
            left_out.append({"reason":"Continued from an earlier run, so its search was not independent","run_count":1});continue
        groups.setdefault(tuple(settings_of(run["config"]).items()),[]).append(run)
    ranked=sorted(groups.items(),key=lambda item:(len({strategy_of(r) for r in item[1]}),len(item[1])),reverse=True)
    if not ranked:return {"matched_settings":None,"strategies":[],"pairs":[],"unmatched":left_out}
    chosen,members=dict(ranked[0][0]),ranked[0][1]
    unmatched=[]
    for key,others in ranked[1:]:
        differences=[f"{label} is {value if value is not None else 'not set'}, not {chosen[name] if chosen[name] is not None else 'not set'}"
                     for (name,label),value in zip(MATCHED,dict(key).values()) if value!=chosen[name]]
        unmatched.append({"reason":"; ".join(differences),"run_count":len(others),
            "strategies":sorted({strategy_of(r) for r in others})})
    by_strategy={}
    for run in members:
        # Newest first, so a re-run of the same seed replaces the older one instead of counting twice.
        by_strategy.setdefault(strategy_of(run),{}).setdefault(run["seed"],run)
    strategies=[]
    for name,seeds in sorted(by_strategy.items()):
        scores={seed:run["test_accuracy"] for seed,run in seeds.items()}
        strategies.append({"strategy":name,**interval(list(scores.values())),
            "best_seed":max(scores,key=scores.get),"worst_seed":min(scores,key=scores.get),
            "best":max(scores.values()),"worst":min(scores.values()),
            "experiment_ids":[run["id"] for run in seeds.values()]})
    pairs=[]
    for index,first in enumerate(strategies):
        for second in strategies[index+1:]:
            a,b=first["strategy"],second["strategy"]
            shared=sorted(set(by_strategy[a])&set(by_strategy[b]),key=str)
            differences=[by_strategy[a][seed]["test_accuracy"]-by_strategy[b][seed]["test_accuracy"] for seed in shared]
            pairs.append({"first":a,"second":b,"matched_seeds":len(shared),"difference":interval(differences),
                "verdict":verdict(a,b,first,second,len(shared))})
    return {"matched_settings":chosen,"strategies":strategies,"pairs":pairs,"unmatched":[*unmatched,*left_out]}
