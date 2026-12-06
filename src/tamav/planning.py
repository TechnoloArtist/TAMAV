"""Source-owned emission-first planning with transparent lexical boundary costs.

This is not a dependency parser, speaker verifier, or speech-duration predictor.
Actual semantic, speaker and TTS gates remain downstream authorities.
"""
from copy import deepcopy
import hashlib
import json
import math
import re

from .source_timeline import join_words


OPEN_LEFT = frozenset((
    'a an the this that these those my your his her its our their '
    'to of for with from by into onto at as and or but because if although '
    'is are was were be been being have has had can could should would must '
    'will shall do does did not i you he she it we they '
    "i'm you're he's she's it's we're they're i've you've we've they've "
    "don't doesn't didn't can't couldn't shouldn't wouldn't"
).split())
ZH_OPEN_LEFT = frozenset(('的', '把', '被', '在', '和', '与', '或', '因为', '如果', '虽然', '为了'))
CONTINUATIONS = frozenset(('go out', 'go on', 'find out', 'look for', 'look at', 'give up',
    'come back', 'take care', 'going to', 'want to', 'used to', 'have to'))
RULES = dict(per_unit_cost=.45, length_weight=.15, short_unit_weight=2.,
    short_unit_sec=1.2, nonterminal_cost=2., lexical_dependency_weight=3.,
    short_gap_weight=.6, natural_gap_sec=.8, maximum_join_gap_sec=1.2,
    shot_reward=.1, shot_tolerance_sec=.5)
TURN_POLICY = 'conservative_qa_v1'


def source_word_clock_sha256(timeline):
    """Bind external turn annotations to the exact source lexical clock, not units."""
    payload = dict(language=timeline['language'], duration_sec=timeline['duration_sec'],
        words=[{key: w[key] for key in ('word_id', 'text', 'start', 'end')}
               for w in timeline['words']])
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True,
        allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def _turn_boundaries(timeline, safe, furthest, explicit):
    """Possible QA turns are risk barriers, never speaker-identity assertions."""
    words = timeline['words']; result = {}; ids = {w['word_id']: i for i, w in enumerate(words)}
    duration = timeline['duration_sec']
    if (type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
            or any(not 0 <= w['start'] <= w['end'] <= duration for w in words)):
        raise ValueError('Turn constraints require a valid source duration/clock')
    binding = source_word_clock_sha256(timeline)

    def add(right, cue):
        if right not in safe:
            raise ValueError('Turn boundary overlaps source speech; cannot shift or force-cut it')
        edge = result.setdefault(right, dict(after_word_id=words[right-1]['word_id'],
            before_word_id=words[right]['word_id'], left_text=words[right-1]['text'],
            right_text=words[right]['text'], left_end_sec=words[right-1]['end'],
            right_start_sec=words[right]['start'], source_prefix_end_sec=furthest[right-1],
            speaker_identity_verified=False, cues=[]))
        edge['cues'].append(cue)

    if not isinstance(explicit, (list, tuple)):
        raise ValueError('Explicit turn boundaries must be a list or tuple')
    for item in explicit:
        if (not isinstance(item, dict) or item.get('trusted') is not True
                or item.get('evidence_type') not in {'manual_source_review', 'acoustic_turn_annotation'}
                or not isinstance(item.get('evidence_ref'), str) or not item['evidence_ref'].strip()
                or item.get('source_words_sha256') != binding):
            raise ValueError('Explicit turn boundary requires trusted provenance and source binding')
        left = ids.get(item.get('after_word_id')); right = ids.get(item.get('before_word_id'))
        if left is None or right is None or right != left+1:
            raise ValueError('Explicit turn boundary must bind adjacent source word IDs')
        for key, expected in (('left_end_sec', words[left]['end']),
                              ('right_start_sec', words[right]['start'])):
            value = item.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value != expected:
                raise ValueError('Explicit turn boundary clock does not match source words')
        add(right, dict(cue_type='explicit_source_turn_boundary',
            evidence_type=item['evidence_type'], evidence_ref=item['evidence_ref'],
            external_trust_is_caller_asserted=True))

    if timeline['language'] in {'en', 'eng'}:
        first_person = {'i', "i'm", "i've", "i'll", "i'd", 'we', "we're", "we've", "we'll", "we'd"}
        addressee = {'you', 'your', "you're", "you've", "you'll", "you'd"}
        interrogatives = {'who', 'what', 'when', 'where', 'why', 'how', 'do', 'does', 'did',
            'are', 'is', 'can', 'could', 'will', 'would', 'have', 'has', 'should', "don't", "isn't"}
        sentence = []
        for i, word in enumerate(words):
            token = re.sub(r"^[^\w]+|[^\w'\u2019]+$", '', word['text'].strip()).lower().replace('\u2019', "'")
            sentence.append(token)
            if i+1 < len(words) and re.search(r"\?[\"'\u201d\u2019]*$", word['text'].strip()):
                response = re.sub(r"^[^\w]+|[^\w'\u2019]+$", '', words[i+1]['text'].strip()).lower().replace('\u2019', "'")
                # Deliberately exclude generic sentence ends, ASR segments and visual labels.
                opening = sentence[1] if sentence[0] == 'so' and len(sentence) > 1 else sentence[0]
                if (opening in interrogatives and addressee.intersection(sentence)
                        and response in first_person | {'yes', 'no', 'yeah', 'nope'}):
                    add(i+1, dict(cue_type='possible_addressed_question_response',
                        question_start_word_id=words[i+1-len(sentence)]['word_id'],
                        question_word_ids=[w['word_id'] for w in words[i+1-len(sentence):i+1]],
                        response_onset=response, not_diarization=True))
            if re.search(r"[!?][\"'\u201d\u2019]*$|(?<!\.)\.(?!\.)[\"'\u201d\u2019]*$", word['text'].strip()):
                sentence = []
    return result, binding


def boundary_evidence(words, right, language):
    """Literal, source-only features; a zero risk is not semantic completeness."""
    if not 0 < right < len(words):
        raise ValueError('Only internal word boundaries have boundary evidence')
    text = words[right-1]['text'].strip()
    terminal = bool(re.search(r'[!?。！？][\"\u201d\u2019]*$|(?<!\.)\.(?!\.)[\"\u201d\u2019]*$', text))
    token = re.sub(r"^[^\w]+|[^\w'\u2019]+$", '', text).lower().replace('\u2019', "'")
    opening = token in (ZH_OPEN_LEFT if language in {'zh', 'zho', 'cmn'} else OPEN_LEFT)
    next_token = re.sub(r"^[^\w]+|[^\w'\u2019]+$", '', words[right]['text'].strip()).lower()
    continuation = token+' '+next_token in CONTINUATIONS
    return dict(after_word_id=words[right-1]['word_id'], before_word_id=words[right]['word_id'],
        left_text=text, right_text=words[right]['text'], terminal=terminal,
        lexical_dependency_risk=bool((opening or continuation) and not terminal),
        cue_type='lexical_rule_not_parse_or_gold')


def plan(timeline, features, *, emission_max_sec=6., planning_max_sec=12.,
         turn_policy='off', explicit_turn_boundaries=()):
    """Turn barriers are opt-in; explicit evidence needs the exact source binding.

    Each explicit boundary supplies trusted=True, evidence_type, evidence_ref,
    source_words_sha256, adjacent after/before_word_id and left_end/right_start_sec.
    Trust is caller-asserted annotation provenance, not authenticated identity.
    """
    if turn_policy not in {'off', TURN_POLICY}:
        raise ValueError('Unknown source turn policy')
    if turn_policy == 'off' and explicit_turn_boundaries != () and explicit_turn_boundaries != []:
        raise ValueError('Explicit turn boundaries require an enabled turn policy')
    if (type(emission_max_sec) not in (int, float) or type(planning_max_sec) not in (int, float)
            or not math.isfinite(emission_max_sec) or not math.isfinite(planning_max_sec)
            or not 0 < emission_max_sec <= 6. or not emission_max_sec <= planning_max_sec <= 12.):
        raise ValueError('Emission and planning caps must be finite, ordered and <=6/12s')
    words = timeline['words']; language = timeline['language']; n = len(words)
    duration = timeline['duration_sec']
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Finite positive source duration required')
    if not n or len({w['word_id'] for w in words}) != n:
        raise ValueError('Unique nonempty source word ownership required')
    furthest = []; previous = -1.; end = 0.
    for word in words:
        a, b = word['start'], word['end']
        if (type(a) not in (int, float) or type(b) not in (int, float)
                or not math.isfinite(a) or not math.isfinite(b) or not 0 <= a <= b <= duration or a < previous):
            raise ValueError('Finite ordered source word times required')
        previous = a; end = max(end, b); furthest.append(end)
    safe = [0] + [i for i in range(1, n) if furthest[i-1] <= words[i]['start']] + [n]
    lexical_counts = [len(w['text']) if language in {'zh', 'zho', 'cmn'} else 1 for w in words]
    mandatory = {i for i in safe[1:-1]
                 if words[i]['start']-furthest[i-1] > RULES['maximum_join_gap_sec']}
    pause_boundaries = sorted(mandatory)
    turn_boundaries = {}; source_binding = None
    if turn_policy != 'off':
        turn_boundaries, source_binding = _turn_boundaries(timeline, safe, furthest, explicit_turn_boundaries)
        mandatory.update(turn_boundaries)
    evidence = {i: boundary_evidence(words, i, language) for i in safe[1:-1]}
    best = {0: 0.}; parents = {}; target = min(4.5, emission_max_sec)
    for right in safe[1:]:
        for left in reversed(safe):
            if left >= right or left not in best:
                continue
            span = furthest[right-1]-words[left]['start']
            if (not 0 < span <= emission_max_sec or sum(lexical_counts[left:right]) > 100
                    or any(left < i < right for i in mandatory)):
                continue
            cost = RULES['per_unit_cost'] + RULES['length_weight']*((span-target)/target)**2
            cost += RULES['short_unit_weight']*(max(0., 1-span/RULES['short_unit_sec']))**2
            if right < n and right not in mandatory:
                cue = evidence[right]
                gap = words[right]['start']-furthest[right-1]
                midpoint = (furthest[right-1]+words[right]['start'])/2
                shot = any(abs(midpoint-s) <= RULES['shot_tolerance_sec'] for s in features['shots'] if s > 0)
                cost += RULES['nonterminal_cost']*float(not cue['terminal'])
                cost += RULES['lexical_dependency_weight']*float(cue['lexical_dependency_risk'])
                cost += RULES['short_gap_weight']*max(0., 1-gap/RULES['natural_gap_sec'])
                cost -= RULES['shot_reward']*float(shot)
            value = best[left]+cost
            if right not in best or value < best[right]:
                best[right], parents[right] = value, left
    if n not in best:
        raise ValueError('No word-safe emission partition; do not force-cut overlapping speech')
    ranges = []; right = n
    while right:
        left = parents[right]; ranges.append((left, right)); right = left
    ranges.reverse()
    units = []; planned = []; current = []; group_start = None

    def flush():
        if not current:
            return
        pid = f'text_{len(planned):05d}'
        selected = [w for a, b in current for w in words[a:b]]
        planned.append(dict(unit_id=pid, start=selected[0]['start'], end=max(w['end'] for w in selected),
            source_text=join_words(selected, language), word_ids=[w['word_id'] for w in selected]))
        for a, b in current:
            selected = words[a:b]
            units.append(dict(unit_id=f'text_{len(units):05d}', planning_unit_id=pid,
                start=selected[0]['start'], end=max(w['end'] for w in selected),
                source_text=join_words(selected, language), word_ids=[w['word_id'] for w in selected]))
        current.clear()

    for a, b in ranges:
        if current and (a in mandatory or furthest[b-1]-group_start > planning_max_sec
                or sum(lexical_counts[current[0][0]:b]) > 100):
            flush()
        if not current:
            group_start = words[a]['start']
        current.append((a, b))
    flush()
    if [wid for unit in units for wid in unit['word_ids']] != [w['word_id'] for w in words]:
        raise ValueError('Source word ownership changed')
    selected_cuts = [dict(deepcopy(evidence[b]), mandatory_pause=b in pause_boundaries)
                     for _, b in ranges[:-1]]
    report = dict(algorithm='emission_first_lexical_guard_v1', rules=deepcopy(RULES),
        emission_max_sec=emission_max_sec, planning_max_sec=planning_max_sec, target_sec=target,
        max_lexical_units=100,
        objective=best[n], selected_boundary_evidence=selected_cuts,
        mandatory_pause_boundaries=pause_boundaries,
        unresolved_lexical_boundaries=sum(r['lexical_dependency_risk'] for r in selected_cuts),
        speaker_change_evidence_used=False, independent_semantic_judgment=False,
        actual_TTS_duration_guaranteed=False, planning_after_emission=True)
    if turn_policy != 'off':
        report.update(algorithm='emission_first_lexical_guard_turn_constraints_v1',
            turn_constraints=dict(policy=turn_policy, source_words_sha256=source_binding,
                mandatory_word_boundaries=sorted(turn_boundaries),
                boundary_evidence=[deepcopy(turn_boundaries[i]) for i in sorted(turn_boundaries)],
                applies_to_emission_and_planning=True, speaker_identity_verified=False,
                heuristic_is_not_diarization=True, semantic_or_AV_pass_claimed=False))
        report['speaker_change_evidence_used'] = bool(explicit_turn_boundaries)
    return units, planned, report
