import unittest
from dataclasses import replace

from tamav.contracts import Fact, Request, Review, candidate_digest, ground, text_issues
from tamav.graph import Config, run
from tamav.memory import Case, advise
from tamav.planning import plan
from tamav.replay import TranscriptReplay, fixture
from tamav.training import relative_advantages
from tamav.visibility import VisibleSpeaker


class WorkflowTests(unittest.TestCase):
    def replay(self, adapter=None, **kwargs):
        return run(fixture(), [.8], 'zh', adapter or TranscriptReplay(), source_family='demo', **kwargs)

    def test_planner_preserves_order_and_does_not_split_at_shot(self):
        emission, context, _ = plan(fixture(), {'shots': [.5]})
        self.assertEqual(len(emission), 1)
        self.assertEqual(emission[0]['word_ids'], ['0', '1', '2', '3'])
        self.assertEqual(context[0]['source_text'], 'Mira called on Tuesday.')

    def test_planner_keeps_mandatory_pause(self):
        source = fixture()
        source['duration_sec'] = 4.
        source['words'][-1].update(start=3., end=3.3)
        units, _, report = plan(source, {'shots': []})
        self.assertEqual([u['word_ids'] for u in units], [['0', '1', '2'], ['3']])
        self.assertEqual(report['mandatory_pause_boundaries'], [3])

    def test_repair_follows_measured_duration(self):
        row = self.replay()['emission'][0]
        trace = row['trace']
        self.assertEqual([r['issues'] for r in trace], [('required_fact_missing',), ('duration_overrun',), ()])
        self.assertEqual(trace[-1]['parent'], trace[1]['id'])
        self.assertEqual(trace[-1]['feedback']['expert'], 'duration')
        self.assertEqual(row['render_windows'][0]['end'], .8)

    def test_disabled_retry_never_authorizes_visual_edits(self):
        class NoVision(TranscriptReplay):
            def visibility(self, unit):
                raise AssertionError('No visual execution on rejected audio')
        out = self.replay(NoVision(), config=Config(repair_rounds=0))
        self.assertEqual(out['status'], 'rejected')
        self.assertEqual(len(out['emission'][0]['trace']), 2)

    def test_untrusted_context_does_not_bind_new_facts(self):
        class WithContext(TranscriptReplay):
            def ground(self, unit, planning_context, language):
                return [Fact('Mira', '米拉'), Fact('unowned', '无关')]
            def translate(self, request):
                self.assert_no_neighbor = all(f.source_span != 'unowned' for f in request.facts)
                return super().translate(request)
        backend = WithContext()
        self.assertEqual(self.replay(backend)['status'], 'render_plan_ready')
        self.assertTrue(backend.assert_no_neighbor)

    def test_review_and_name_are_checked_per_candidate(self):
        from tamav.contracts import Unit
        unit = Unit('u', 'Ask Lin.', ('a',), 0, 1, 'bound')
        req = Request(unit, 'en', ground(unit, [Fact('Lin', 'Lin')]))
        good = Review(candidate_digest(unit, 'en', 'Ask Lin.'), True)
        self.assertEqual(text_issues(req, 'Ask Lina.', good), ('stale_semantic_review',))
        wrong = Review(candidate_digest(unit, 'en', 'Ask Lina.'), True)
        self.assertEqual(text_issues(req, 'Ask Lina.', wrong), ('required_fact_missing',))

    def test_cumulative_speed_and_identity_regression_reject(self):
        class Unsafe(TranscriptReplay):
            def synthesize(self, *args):
                out = super().synthesize(*args)
                if out.seconds < 1.8:
                    return replace(out, synthesis_rate=1.1, post_rate=1.1)
                return out
        self.assertIn('invalid_or_excessive_speed', self.replay(Unsafe())['emission'][0]['trace'][-1]['issues'])

        class DifferentVoice(TranscriptReplay):
            def synthesize(self, *args):
                out = super().synthesize(*args)
                return replace(out, speaker_similarity=.1) if out.seconds < 1.8 else out
        self.assertEqual(self.replay(DifferentVoice())['status'], 'rejected')

    def test_conflicting_speakers_cannot_gate_picture(self):
        class Ambiguous(TranscriptReplay):
            def visibility(self, unit):
                return super().visibility(unit) + [VisibleSpeaker(unit.source_digest, 'spk-2', .4, .6, True, False)]
        row = self.replay(Ambiguous())['emission'][0]
        self.assertEqual(row['visual_route'], 'preserve_source')
        self.assertIsNotNone(row['audio'])

    def test_memory_excludes_same_source_and_unmeasured_rows(self):
        data = [Case('local', 'demo', 'en2zh', 'duration_overrun', 1.1, 10, True),
                Case('unmeasured', 'other', 'en2zh', 'duration_overrun', 1.1, 10),
                Case('valid', 'third', 'en2zh', 'duration_overrun', 1.2, .2, True)]
        advice = advise(data, source_family='demo', direction='en2zh', issue='duration_overrun', ratio=1.13)
        self.assertEqual(advice['cases'], ['valid'])

    def test_replay_advantage_is_group_relative(self):
        self.assertEqual(relative_advantages([0., 1.]), (-1., 1.))
        self.assertEqual(relative_advantages([.5, .5]), (0., 0.))


class OptionalTests(unittest.TestCase):
    def test_mask_protects_nonmouth_pixels(self):
        try:
            import cv2  # noqa: F401
            import numpy as np
        except ImportError:
            self.skipTest('vision extra not installed')
        from tamav.compositing import composite
        original = np.zeros((11, 11, 3), dtype=np.uint8)
        prediction = np.full_like(original, 255)
        mask = np.zeros((11, 11), dtype=np.uint8)
        mask[2:9, 2:9] = 1
        result, audit = composite(original, prediction, mask)
        self.assertEqual(audit['outside_support_edited_pixels'], 0)
        self.assertEqual(result[5, 5, 0], 255)
        self.assertTrue(np.array_equal(result[mask == 0], original[mask == 0]))

    def test_grpo_reference_loss_backpropagates(self):
        try:
            import torch
        except ImportError:
            self.skipTest('training extra not installed')
        from tamav.training import grpo_loss
        current = torch.full((2, 2), -.4, requires_grad=True)
        old = torch.full_like(current, -.5)
        reference = torch.full_like(current, -.6)
        mask = torch.tensor([[1, 1], [1, 0]])
        loss = grpo_loss(current, old, reference, torch.tensor([1., -1.]), mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(current.grad[1, 1].item(), 0.)
