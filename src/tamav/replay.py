"""Synthetic smoke test. It proves control flow, not media generation quality."""

import json

from .contracts import Fact, Review, Speech, digest
from .graph import run
from .visibility import VisibleSpeaker


def fixture():
    words = [dict(word_id=str(i), text=text, start=start, end=end) for i, (text, start, end) in enumerate([
        ('Mira', 0., .28), ('called', .30, .69), ('on', .70, .88), ('Tuesday.', .91, 1.80),
    ])]
    return dict(language='en', duration_sec=2., words=words)


class TranscriptReplay:
    def ground(self, unit, planning_context, target_language):
        return [Fact('Mira', '米拉'), Fact('Tuesday.', '周二')]

    def translate(self, request):
        if request.feedback:
            return ['米拉周二打了电话。']
        return ['周二有人打了电话。', '米拉在周二的时候打了电话。']

    def review(self, request, text, key):
        return Review(key, True, ('synthetic reviewer',))

    def synthesize(self, unit, language, text, key, rate_cap):
        compact = '时候' not in text
        return Speech(key, digest('simulated', text), 'fixture:' + key, 1.72 if compact else 2.05,
                      1., 1., .02, .9, ((.04, 1.54),), .63 if compact else .62, 3.8)

    def visibility(self, unit):
        return [VisibleSpeaker(unit.source_digest, 'spk-1', 0., .8, True, True, 'fixture:mouth-mask')]


def main():
    output = run(fixture(), [.8], 'zh', TranscriptReplay(), source_family='synthetic-only')
    output['scope'] = 'synthetic control-flow replay; no media outputs'
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
