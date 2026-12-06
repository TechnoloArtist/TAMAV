"""Source-excluded quality memory. Retrieved cases provide advice, never acceptance."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Case:
    case_id: str
    source_family: str
    direction: str
    issue: str
    baseline_ratio: float
    observed_gain: float
    measured: bool = False


def advise(cases, *, source_family, direction, issue, ratio, maximum=3):
    eligible = {}
    for case in cases:
        if (not case.case_id or not case.source_family or case.measured is not True
                or case.source_family == source_family or case.direction != direction or case.issue != issue
                or not isfinite(case.baseline_ratio) or not isfinite(case.observed_gain)
                or case.baseline_ratio <= 0 or abs(case.baseline_ratio-ratio) > .5):
            continue
        item = (abs(case.baseline_ratio-ratio), case.case_id, case)
        if case.source_family not in eligible or item[:2] < eligible[case.source_family][:2]:
            eligible[case.source_family] = item
    neighbors = sorted(eligible.values(), key=lambda x: x[:2])[:maximum]
    if not neighbors:
        return {'route': 'abstain', 'cases': []}
    gain = sum(case.observed_gain/(1+d) for d, _, case in neighbors) / sum(1/(1+d) for d, _, _ in neighbors)
    return {'route': 'rewrite' if gain > 0 else 'abstain', 'cases': [c.case_id for _, _, c in neighbors]}
