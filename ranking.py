"""Which response did reviewers prefer?."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def analyze(data):
    names = sorted(data["responses"])
    if len(names) < 2 or not data["votes"]:
        raise ValueError("Need responses and comparisons")
    groups, seen, reasons = defaultdict(list), set(), Counter()
    edges = {k:set() for k in names}
    design = []
    for vote in data["votes"]:
        winner, loser = vote["winner"], vote["loser"]
        if winner == loser or {winner,loser} - set(names):
            raise ValueError("Bad response pair")
        pair = tuple(sorted((winner,loser)))
        key = (pair,vote["reviewer"])
        if key in seen:
            raise ValueError("Duplicate reviewer for this pair")
        if vote["criterion"] not in data["rubric"] or not vote["reason"].strip():
            raise ValueError("Missing rubric evidence")
        seen.add(key)
        groups[pair].append(winner)
        reasons[vote["criterion"]] += 1
        edges[winner].add(loser)
        edges[loser].add(winner)
        design.append([int(k==winner)-int(k==loser) for k in names])

    reached = {names[0]}
    for _ in names:
        reached.update(set().union(*(edges[k] for k in reached)))
    if reached != set(names):
        raise ValueError("Disconnected comparison graph")
    x = np.asarray(design)

    def loss(beta):
        margin = x @ beta
        objective = np.logaddexp(0,-margin).sum() + 0.5 * (beta @ beta)
        return objective, beta - x.T @ expit(-margin)

    fit = minimize(loss, np.zeros(len(names)), jac=True)
    if not fit.success:
        raise ValueError(fit.message)
    ratings = sorted(zip(names,fit.x), key=lambda item:-item[1])
    agreements = [a==b for votes in groups.values() for a,b in combinations(votes,2)]
    return {"ranking":[{"id":name,"score":round(float(v),4)} for name,v in ratings],
            "reviewer_agreement":round(sum(agreements)/len(agreements),4) if agreements else None,
            "disputed_pairs":[list(k) for k,v in groups.items() if len(set(v))>1],
            "criterion_counts":dict(reasons)}

def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path(__file__).with_name("example.json"))
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        report = analyze(payload)
        output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
