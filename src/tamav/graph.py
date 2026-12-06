"""Core agent scheduler; waveform, face analysis, and rendering backends are external."""

from dataclasses import asdict, dataclass, replace
from itertools import islice
from typing import Iterable, Protocol

from . import memory, planning, search
from .contracts import (Fact, Request, Review, SPEED_CAP, Speech, Unit, audio_issues, candidate_digest,
                        digest, finite, ground, non_regression, text_issues)
from .visibility import VisibleSpeaker, authorize


class Backend(Protocol):
    """Adapters provide measured observations, not implicit scores or defaults."""

    def ground(self, unit: Unit, planning_context: str, target_language: str) -> Iterable[Fact]: ...
    def translate(self, request: Request) -> Iterable[str]: ...
    def review(self, request: Request, text: str, key: str) -> Review: ...
    def synthesize(self, unit: Unit, language: str, text: str, key: str, rate_cap: float) -> Speech: ...
    def visibility(self, unit: Unit) -> Iterable[VisibleSpeaker]: ...


@dataclass(frozen=True)
class Config:
    beam: int = 2
    repair_rounds: int = 1
    max_agreement_error: float = .25
    minimum_coverage: float = .50

    def __post_init__(self):
        if (type(self.beam) is not int or not 1 <= self.beam <= 4
                or type(self.repair_rounds) is not int or not 0 <= self.repair_rounds <= 2
                or not finite(self.max_agreement_error, 0, 1) or not finite(self.minimum_coverage, 0, 1)):
            raise ValueError('Invalid candidate budget or quality gate')


def critic(trace, case_memory, unit, source_family, direction):
    latest = trace[-1]
    issue = latest['issues'][0]
    speech = latest['speech']
    expert = {'duration_overrun': 'duration', 'low_voiced_coverage': 'duration',
              'tts_text_mismatch': 'speech'}.get(issue, 'text')
    ratio = speech.seconds/unit.slot if speech and finite(speech.seconds, 1e-6, float('inf')) else None
    feedback = dict(expert=expert, issues=latest['issues'], slot_seconds=unit.slot)
    if ratio is not None:
        feedback.update(measured_seconds=speech.seconds, advisory_ratio=ratio,
                        advisory_spoken_units=max(1, round(search.spoken_units(latest['text'])/ratio)))
        feedback['memory'] = memory.advise(case_memory, source_family=source_family, direction=direction,
                                           issue=issue, ratio=ratio)
    return feedback


def evaluate(backend, request, config, seen, depth, parent):
    output = []
    for text in islice(backend.translate(request), config.beam):
        if not isinstance(text, str) or text in seen:
            continue
        seen.add(text)
        unit = request.unit
        key = candidate_digest(unit, request.language, text)
        review = backend.review(request, text, key)
        issues = text_issues(request, text, review)
        speech = None
        if not issues:
            speech = backend.synthesize(unit, request.language, text, key, SPEED_CAP)
            issues = audio_issues(unit, speech, key, max_error=config.max_agreement_error,
                                  min_coverage=config.minimum_coverage)
        output.append(dict(id=key, parent=parent, depth=depth, text=text, speech=speech,
                           issues=issues, feedback=request.feedback, review=review.reasons))
    return output


def best(rows, slot):
    return search.select([dict(id=r['id'], row=r, review={'verdict': 'pass'}, observation=dict(
        status='measured', seconds=r['speech'].seconds, target_seconds=slot,
        NMOS=r['speech'].naturalness, WER=r['speech'].agreement_error, cumulative_rate=r['speech'].rate,
        feasible=True, content_pass=True)) for r in rows])


def run(timeline, shots, target_language, backend, *, source_family, config=Config(), cases=(), **planner_options):
    """Return an auditable audio/render plan or an explicit rejection, never model fallback audio."""
    if not source_family or not target_language:
        raise ValueError('Source family and target language are required')
    shots = tuple(shots)
    if any(not finite(t, 0, timeline['duration_sec']) for t in shots):
        raise ValueError('Shot cues must use the source clock')
    emission, planning_units, report = planning.plan(timeline, {'shots': shots}, **planner_options)
    contexts = {p['unit_id']: p['source_text'] for p in planning_units}
    direction = timeline['language'] + '2' + target_language
    units, decisions = [], []
    cases = tuple(cases)
    for segment in emission:
        word_ids = tuple(segment['word_ids'])
        text = segment['source_text']
        unit = Unit(segment['unit_id'], text, word_ids, segment['start'], segment['end'],
                    digest(source_family, word_ids, text, segment['start'], segment['end']))
        facts = ground(unit, backend.ground(unit, contexts[segment['planning_unit_id']], target_language))
        request = Request(unit, target_language, facts)
        seen = set()
        trace = evaluate(backend, request, config, seen, 0, None)
        baseline = next((r['speech'] for r in trace if r['speech']), None)
        winner = None
        for level in range(config.repair_rounds + 1):
            feasible = [r for r in trace if not r['issues'] and r['speech']
                        and finite(r['speech'].naturalness, 1, 5)
                        and (r['depth'] == 0 or baseline is None or non_regression(baseline, r['speech']))]
            if feasible:
                winner = best(feasible, unit.slot)['row']
                break
            if level == config.repair_rounds or not trace:
                break
            # A feasible but unscored waveform cannot be silently ranked.
            failed = [row for row in trace if row['issues']]
            if not failed:
                break
            parent = failed[-1]
            advice = critic([parent], cases, unit, source_family, direction)
            trace.extend(evaluate(backend, replace(request, feedback=advice), config, seen, level+1, parent['id']))
        units.append(unit)
        decisions.append(dict(unit=asdict(unit), selected=winner['id'] if winner else None,
                              trace=[dict(row, speech=asdict(row['speech']) if row['speech'] else None) for row in trace],
                              status='audio_verified' if winner else 'rejected', render_windows=[],
                              text=winner['text'] if winner else None, waveform=winner['speech'] if winner else None))

    passed = all(row['waveform'] is not None for row in decisions)
    for unit, row in zip(units, decisions):
        waveform = row.pop('waveform')
        row['audio'] = asdict(waveform) if waveform else None
        if passed:
            row['render_windows'] = authorize(unit, waveform, backend.visibility(unit))
            row['visual_route'] = 'reconstruct_supported' if row['render_windows'] else 'preserve_source'
    return dict(status='render_plan_ready' if passed else 'rejected', source_family=source_family,
                planner=report, emission=decisions, target_language=target_language)
