# Which response did reviewers prefer?

A response can sound polished and still give the wrong answer. This miniature preference study keeps the ranking, individual votes and the reasons for disagreement visible.

Response A ranks first. Reviewers agree on two of three comparisons. The B versus C disagreement reveals how an incorrect calculation can still receive a vote for following instructions.

## Run the example

Use Python 3.11 or 3.12 in a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python ranking.py
python ranking.py example.json -o report.json
python -m unittest -v
```

[Sample input](example.json) · [Example output](result.json) · [Implementation](ranking.py) · [Tests](test_ranking.py)

## How it works

For each comparison, record one winner, one loser, one criterion and a written reason. Each reviewer votes once per pair. Fit a Bradley-Terry model with a unit L2 penalty to keep scores finite even when a response never loses. The logistic function of a score difference estimates the pairwise preference under the fitted model.

Agreement is the fraction of matching votes among all pairs of reviewers rating the same comparison. Look at disputed pairs before accepting the ranking.

## Interpretation and limits

These six fictional judgments illustrate conflicting priorities. The score measures preference, not correctness. No model training records or proprietary evaluation rubrics are included.

Author · Cedric Singa
