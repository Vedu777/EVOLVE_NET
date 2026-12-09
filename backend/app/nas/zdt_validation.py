"""Recognized continuous NSGA-II benchmark used to validate the optimizer operators."""
import math
import random

from .objectives import Objective, crowding_distance, non_dominated_sort, zdt1
from .selection import ParetoSelection


_OBJECTIVES=(Objective("f1","min"),Objective("f2","min"))


def _evaluate(vector):
    f1,f2=zdt1(vector)
    return {"vector":vector,"metrics":{"f1":f1,"f2":f2}}


def _sbx(a,b,rng,eta=20,probability=.9):
    if rng.random()>probability: return list(a),list(b)
    left=[]; right=[]
    for x,y in zip(a,b):
        if rng.random()>.5 or abs(x-y)<1e-14:
            left.append(x); right.append(y); continue
        lo,hi=sorted((x,y)); rand=rng.random()
        beta=1+2*lo/(hi-lo); alpha=2-beta**(-(eta+1))
        beta_q=(rand*alpha)**(1/(eta+1)) if rand<=1/alpha else (1/(2-rand*alpha))**(1/(eta+1))
        child1=.5*((lo+hi)-beta_q*(hi-lo))
        beta=1+2*(1-hi)/(hi-lo); alpha=2-beta**(-(eta+1))
        beta_q=(rand*alpha)**(1/(eta+1)) if rand<=1/alpha else (1/(2-rand*alpha))**(1/(eta+1))
        child2=.5*((lo+hi)+beta_q*(hi-lo))
        if rng.random()<.5: child1,child2=child2,child1
        left.append(min(1.,max(0.,child1))); right.append(min(1.,max(0.,child2)))
    return left,right


def _mutate(vector,rng,eta=20,probability=None):
    probability=1/len(vector) if probability is None else probability
    result=list(vector)
    for index,value in enumerate(result):
        if rng.random()>=probability: continue
        delta1=value; delta2=1-value; rand=rng.random(); power=1/(eta+1)
        if rand<.5:
            xy=1-delta1; val=2*rand+(1-2*rand)*xy**(eta+1); delta=val**power-1
        else:
            xy=1-delta2; val=2*(1-rand)+2*(rand-.5)*xy**(eta+1); delta=1-val**power
        result[index]=min(1.,max(0.,value+delta))
    return result


def hypervolume_2d(points, reference=(1.1,1.1)):
    """Exact minimization hypervolume in two dimensions for a non-dominated point set."""
    valid=sorted((x,y) for x,y in points if x<reference[0] and y<reference[1])
    if not valid: return 0.0
    front=[]; best_y=math.inf
    for x,y in valid:
        if y<best_y:
            front.append((x,y)); best_y=y
    area=0.0; previous_x=reference[0]
    for x,y in reversed(front):
        area+=(previous_x-x)*(reference[1]-y); previous_x=x
    return area


def run_zdt1_nsga2(*, population_size=64, generations=80, variables=30, seed=0):
    if population_size<4 or generations<1 or variables<2:
        raise ValueError("ZDT1 validation needs population >=4, generations >=1, variables >=2")
    rng=random.Random(seed); selector=ParetoSelection()
    population=[_evaluate([rng.random() for _ in range(variables)]) for _ in range(population_size)]
    history=[]
    for generation in range(generations):
        parents=selector.select(population,population_size,rng=rng,objectives=_OBJECTIVES,replacement=True)
        children=[]
        for index in range(0,population_size,2):
            p1,p2=parents[index],parents[(index+1)%population_size]
            c1,c2=_sbx(p1["vector"],p2["vector"],rng)
            children.extend((_evaluate(_mutate(c1,rng)),_evaluate(_mutate(c2,rng))))
        population=selector.select(population+children,population_size,
                                   rng=rng,objectives=_OBJECTIVES)
        fronts,_=non_dominated_sort([x["metrics"] for x in population],_OBJECTIVES)
        front=[population[index] for index in fronts[0]]
        history.append({"generation":generation,
            "pareto_front_size":len(front),
            "hypervolume":hypervolume_2d([(x["metrics"]["f1"],x["metrics"]["f2"]) for x in front]),
            "mean_g":sum(1+9*sum(x["vector"][1:])/(variables-1) for x in population)/len(population)})
    fronts,_=non_dominated_sort([x["metrics"] for x in population],_OBJECTIVES)
    front=[population[index] for index in fronts[0]]
    return {"population":population,"pareto_front":front,"history":history,
        "hypervolume":hypervolume_2d([(x["metrics"]["f1"],x["metrics"]["f2"]) for x in front]),
        "objectives":["f1:minimize","f2:minimize"],"reference_point":[1.1,1.1],
        "seed":seed,"variables":variables,"population_size":population_size,"generations":generations}
