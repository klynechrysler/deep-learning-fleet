import hashlib
import json
from itertools import chain
from statistics import fmean

REFERENCE_SHA256 = "a6fb0b933d2aa88384855004536c6e8ac3ee8b75b42b85fa1df5fd7835aa756c"
THRESHOLD = 0.13009999692440033
METRICS = ("subject_precision", "subject_recall", "subject_edge_recall")


def load_reference(path):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Expected the frozen v4 comparison.json")
    return json.loads(payload)["runs"]["context-tversky"]


def _scores(row, subjects):
    if not isinstance(row, dict) or row.get("threshold") != THRESHOLD:
        raise ValueError("Expected the frozen v4 cutoff")
    for name in METRICS:
        values = row.get(name)
        if not isinstance(values, dict) or values.keys() != subjects:
            raise ValueError("Expected the same validation subjects for each metric")
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values.values()):
            raise ValueError("Expected finite fractions in [0, 1]")
    scores = []
    for subject in subjects:
        p, r, e = (row[key][subject] for key in METRICS)
        dice = 2 * p * r / (p + r) if p + r else 0.0
        scores.append((p, r, e, dice))
    return scores


def decide(reference, cpu, checks=()):
    subjects = reference["subject_precision"].keys()
    if len(subjects) != 4:
        raise ValueError("Expected four validation subjects")
    baseline = _scores(reference, subjects)
    precision = fmean(row[0] for row in baseline)
    previous_regression = False
    action = "start"
    for index, (step, row) in enumerate(chain([(0, cpu)], checks)):
        if type(step) is not int or step != index * 200 or action in {"stop", "review"}:
            raise ValueError("Missing check or pilot already ended")
        scores = _scores(row, subjects)
        regression = any(
            value < original
            for current, frozen in zip(scores, baseline, strict=True)
            for value, original in zip(current, frozen, strict=True)
        )
        p, r, e, dice = zip(*scores, strict=True)
        if (
            not regression
            and min(r) >= 0.8
            and fmean(p) >= 0.27
            and fmean(e) >= 0.8737
            and fmean(dice) >= 0.3772
        ):
            action = "review"
        elif step == 0:
            action = "stop" if regression or fmean(p) <= precision else "pilot"
        elif step >= 800 or (regression and previous_regression):
            action = "stop"
        else:
            action = "continue"
        previous_regression = regression
    return action
