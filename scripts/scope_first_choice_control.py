"""Run with PYTHONPATH=src. Mechanism control only, NOT SkillRadar scores."""
from collections import Counter
import itertools as it
import json
import random
from skill_discriminator.pt import complete_coverage

def trial(seed):
    rng = random.Random(seed)
    out = {}
    for k in (2,3,4):
        tally = Counter()
        for p in (.16,.28,.44):
            for _ in range(600):
                universe = list(map(str, range(rng.randint(5,14))))
                skills = [{x for x in universe if rng.random()<p} for _ in range(10)]
                order, seen, remaining = [], set(), set(range(10))
                while remaining:
                    best = min(remaining,key=lambda i:(-len(skills[i]-seen),-len(skills[i]),i))
                    seen.update(skills[best])
                    order.append(best)
                    remaining.remove(best)
                def count(bundle):
                    return len(set().union(*(skills[i] for i in bundle)))
                g = count(order[:k])
                fixed = max(count((order[0],)+rest) for rest in it.combinations(order[1:],k-1))
                exact = count(complete_coverage(skills,order,k))
                assert g<=fixed<=exact
                tally.update(n=1,greedy=g,locked=fixed,scope=exact,vs_greedy=int(exact>g),
                             vs_locked=int(exact>fixed), improved_by_replacing_later=int(fixed>g))
        out[k]=dict(tally)
    return out

if __name__=='__main__':
    results={seed:trial(seed) for seed in (581,582,583,584,585)}
    assert sum(item['vs_greedy'] for item in results[581].values())==296
    print(json.dumps(results,indent=2))
