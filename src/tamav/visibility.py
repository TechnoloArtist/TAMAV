"""Intersect observed speech, a source-owned slot, and verified mouth support."""

from dataclasses import dataclass

from .contracts import finite


@dataclass(frozen=True)
class VisibleSpeaker:
    source_digest: str
    speaker: str
    start: float
    end: float
    active: bool
    mouth_visible: bool
    mask_ref: str | None = None


def authorize(unit, speech, evidence):
    """No trusted target means unchanged picture, not dropped speech."""
    valid = [x for x in evidence if x.source_digest == unit.source_digest and x.speaker
             and finite(x.start, 0, unit.end) and finite(x.end, x.start + 1e-6, float('inf'))]
    windows = []
    for face in valid:
        if face.active is not True or face.mouth_visible is not True or not face.mask_ref:
            continue
        for left, right in speech.voiced:
            start = max(unit.start + left, face.start)
            end = min(unit.start + right, unit.end, face.end)
            conflict = any(other.speaker != face.speaker and other.active is True
                           and other.start < end and other.end > start for other in valid)
            if end > start and not conflict:
                windows.append((start, end, face.speaker, face.mask_ref))
    # A backend must not reconstruct twice over overlapping regions.
    result = []
    for start, end, speaker, mask in sorted(set(windows)):
        if result and start < result[-1]['end']:
            previous = result[-1]
            if (speaker, mask) != (previous['speaker'], previous['mask_ref']):
                return []
            previous['end'] = max(previous['end'], end)
        else:
            result.append(dict(start=start, end=end, speaker=speaker, mask_ref=mask,
                               waveform_sha256=speech.waveform_sha256))
    return result
