"""Artifact-bound evidence passed between the model adapters and policy agents."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
import json
import re

SPEED_CAP = 1.20


def digest(*values):
    data = json.dumps(values, ensure_ascii=True, sort_keys=True, allow_nan=False)
    return sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class Unit:
    id: str
    text: str
    owned_words: tuple[str, ...]
    start: float
    end: float
    source_digest: str

    @property
    def slot(self):
        return self.end - self.start


@dataclass(frozen=True)
class Fact:
    source_span: str
    target_required: str


@dataclass(frozen=True)
class Request:
    unit: Unit
    language: str
    facts: tuple[Fact, ...] = ()
    feedback: dict | None = None


@dataclass(frozen=True)
class Review:
    candidate_digest: str
    passed: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Speech:
    candidate_digest: str
    waveform_sha256: str
    artifact: str
    seconds: float
    synthesis_rate: float
    post_rate: float
    agreement_error: float
    coverage: float
    voiced: tuple[tuple[float, float], ...] = ()
    speaker_similarity: float | None = None
    naturalness: float | None = None

    @property
    def rate(self):
        return self.synthesis_rate * self.post_rate


def candidate_digest(unit, language, text):
    return digest(unit.source_digest, language, text)


def ground(unit, proposed):
    """Suggestions from neighboring utterances never become compulsory facts."""
    return tuple(dict.fromkeys(f for f in proposed if f.source_span and f.target_required
                               and f.source_span in unit.text))


def text_issues(request, text, review):
    if not text.strip():
        return ('empty_translation',)
    if review.candidate_digest != candidate_digest(request.unit, request.language, text):
        return ('stale_semantic_review',)
    def contains(term):
        start = r'(?<!\w)' if term[0].isascii() and term[0].isalnum() else ''
        end = r'(?!\w)' if term[-1].isascii() and term[-1].isalnum() else ''
        return re.search(start + re.escape(term) + end, text, re.IGNORECASE) is not None

    missing = tuple(f.target_required for f in request.facts if not contains(f.target_required))
    return (('required_fact_missing',) if missing else ()) + (() if review.passed is True else ('semantic_review_failed',))


def finite(value, low, high):
    return type(value) in (int, float) and isfinite(value) and low <= value <= high


def audio_issues(unit, speech, key, *, max_error, min_coverage):
    if (speech.candidate_digest != key or not speech.artifact
            or re.fullmatch(r'[0-9a-f]{64}', speech.waveform_sha256) is None):
        return ('unbound_waveform',)
    if not (finite(speech.seconds, 1e-6, float('inf')) and finite(speech.synthesis_rate, 1e-6, SPEED_CAP)
            and finite(speech.post_rate, 1e-6, SPEED_CAP) and speech.rate <= SPEED_CAP):
        return ('invalid_or_excessive_speed',)
    faults = []
    if speech.seconds > unit.slot + .04:
        faults.append('duration_overrun')
    if not finite(speech.agreement_error, 0, max_error):
        faults.append('tts_text_mismatch')
    if not finite(speech.coverage, min_coverage, 1):
        faults.append('low_voiced_coverage')
    end = 0.
    for start, stop in speech.voiced:
        if not (finite(start, end, speech.seconds) and finite(stop, start + 1e-6, speech.seconds)):
            faults.append('invalid_voiced_clock')
            break
        end = stop
    return tuple(faults)


def non_regression(before, after):
    """On recovery, absent identity or naturalness evidence is not a pass."""
    values = ((before.speaker_similarity, after.speaker_similarity, -1., 1., .03),
              (before.naturalness, after.naturalness, 1., 5., .20))
    return all(finite(x, lo, hi) and finite(y, lo, hi) and y >= x - margin for x, y, lo, hi, margin in values)
