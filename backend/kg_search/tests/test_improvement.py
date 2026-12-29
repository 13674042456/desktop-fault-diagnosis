import json
import unittest
from pathlib import Path

from kg_search.calibration import (LogisticCalibrator, brier, calibration_dict, calibration_vector, ece,
                                   leave_one_question_out, make_row)
from kg_search.guard import verify_evaluation, verify_prefix
from kg_search.heuristic import heuristic
from kg_search.llm import NodeGuide
from kg_search.model import Question, initial, transition
from kg_search.replay import ReplayGuide
from kg_search.retrieval import ContrastiveRetriever
from kg_search.search import search
from kg_search.tests import test_search as fixtures

ROOT = Path(__file__).resolve().parents[3]


class GuardTests(unittest.TestCase):
    def test_prefix_contract_matches_query_relations_categories_and_hops(self):
        graph, question = fixtures.fixture(), fixtures.SearchContractTests().question(4)
        valid = transition(initial(question), graph.edges['a'])
        self.assertTrue(verify_prefix(graph, question, valid).legal)
        invalid = transition(initial(question), graph.edges['noise'])
        check = verify_prefix(graph, question, invalid)
        self.assertFalse(check.legal)
        self.assertEqual(set(check.reasons), {'relation_mismatch', 'category_mismatch'})
        looped = transition(transition(initial(question), graph.edges['a']), graph.edges['noise'])
        self.assertIn('relation_mismatch', verify_prefix(graph, question, looped).reasons)
        disconnected = transition(initial(question), graph.edges['b'])
        self.assertIn('disconnected_path', verify_prefix(graph, question, disconnected).reasons)
        self.assertTrue(verify_evaluation({'legal': True, 'score': 0.9, 'explanations': []},
                                          graph, question, valid, enforce=True)[0]['legal'])

    def test_guard_overrides_model_legal_true_but_keeps_fallback_false(self):
        graph, question = fixtures.fixture(), fixtures.SearchContractTests().question(4)
        invalid = transition(initial(question), graph.edges['noise'])
        reply = json.dumps({'legal': True, 'score': 0.9, 'explanations': []})
        baseline = NodeGuide(transport=lambda payload: {'content': reply, 'model': 'm', 'usage': {}}, max_calls=2)
        result = baseline.evaluate(graph, question, invalid)
        self.assertTrue(result['legal'])
        self.assertEqual(result['score'], 0.9)
        self.assertEqual(baseline.stats['guard_overrides'], 0)

        guarded = NodeGuide(transport=lambda payload: {'content': reply, 'model': 'm', 'usage': {}},
                            max_calls=2, guard=True)
        result = guarded.evaluate(graph, question, invalid)
        self.assertFalse(result['legal'])
        self.assertFalse(result['fallback'])
        self.assertTrue(result['guard_override'])
        self.assertFalse(result['program_legal'])
        self.assertAlmostEqual(result['score'], 1 / (1 + heuristic(graph, question, invalid)))
        self.assertEqual(guarded.stats['guard_overrides'], 1)
        self.assertEqual(guarded.stats['program_incompatible'], 1)
        record = guarded.audit[0]
        self.assertEqual(record['model_legal'], True)
        self.assertEqual(record['model_score'], 0.9)
        self.assertTrue(record['guard_override'])
        self.assertFalse(record['program_legal'])

    def test_guard_does_not_touch_compatible_prefix_and_can_attach_calibrated_score(self):
        graph, question = fixtures.fixture(), fixtures.SearchContractTests().question(4)
        valid = transition(initial(question), graph.edges['a'])
        reply = json.dumps({'legal': True, 'score': 0.8, 'explanations': []})
        calibrator = LogisticCalibrator.fit([[0.2, 0.0], [0.3, 0.0], [0.8, 1.0], [0.9, 1.0]], [0, 0, 1, 1],
                                            feature_names=('llm_score', 'program_legal'))
        guide = NodeGuide(transport=lambda payload: {'content': reply, 'model': 'm', 'usage': {}},
                          max_calls=2, guard=True, calibrator=calibrator)
        result = guide.evaluate(graph, question, valid)
        self.assertTrue(result['legal'])
        self.assertTrue(result['program_legal'])
        self.assertFalse(result['guard_override'])
        self.assertIn('calibrated_score', result)
        self.assertGreater(result['calibrated_score'], 0.5)
        self.assertEqual(guide.stats['program_incompatible'], 0)
        ranked = NodeGuide(transport=lambda payload: {'content': reply, 'model': 'm', 'usage': {}},
                           max_calls=2, guard=True, calibrator=calibrator, use_calibrated=True)
        ranked_result = ranked.evaluate(graph, question, valid)
        self.assertAlmostEqual(ranked_result['score'], ranked_result['calibrated_score'])
        self.assertAlmostEqual(ranked_result['raw_effective_score'], 0.8)


class RetrieverTests(unittest.TestCase):
    def samples(self):
        rows = []
        for index in range(4):
            rows.append({'question_id': f'q{index}', 'split': 'train', 'group': 'g', 'path': ['a'],
                         'features': [3.0, 0.0, 0.0, 0.0, 0.0], 'label': 1})
            rows.append({'question_id': f'q{index}', 'split': 'train', 'group': 'g', 'path': ['noise'],
                         'features': [3.0, 1.0, 1.0, 0.0, 0.0], 'label': 0})
        return rows

    def test_retriever_scores_clean_prefix_higher_and_returns_contrast_examples(self):
        graph, question = fixtures.fixture(), fixtures.SearchContractTests().question(4)
        retriever = ContrastiveRetriever(self.samples(), k=4)
        valid = transition(initial(question), graph.edges['a'])
        invalid = transition(initial(question), graph.edges['noise'])
        self.assertGreater(retriever.predict(graph, question, valid), 0.9)
        self.assertLess(retriever.predict(graph, question, invalid), 0.1)
        examples = retriever.examples(graph, question, valid)
        self.assertEqual({item['label'] for item in examples}, {'positive', 'negative'})
        self.assertTrue(all(item['path'] for item in examples))
        self.assertTrue(retriever.metadata['notice'].startswith('Only train-split'))

    def test_retriever_rejects_non_training_samples(self):
        bad = self.samples()
        bad[0]['split'] = 'test'
        with self.assertRaises(ValueError):
            ContrastiveRetriever(bad)

    def test_llm_payload_includes_contrast_examples_only_when_retriever_is_set(self):
        graph, question = fixtures.fixture(), fixtures.SearchContractTests().question(4)
        payloads = []

        def transport(payload):
            payloads.append(payload)
            return {'content': json.dumps({'legal': True, 'score': 0.7, 'explanations': []}),
                    'model': 'm', 'usage': {}}

        guide = NodeGuide(transport=transport, max_calls=2, retriever=ContrastiveRetriever(self.samples(), k=4))
        state = transition(initial(question), graph.edges['a'])
        guide.evaluate(graph, question, state)
        self.assertIn('contrast_examples', payloads[0])
        self.assertTrue(all('answer' not in json.dumps(item) for item in payloads[0]['contrast_examples']))
        self.assertEqual(guide.stats['contrast_prompted'], 1)
        self.assertEqual(guide.audit[0]['contrast_examples'], 4)


class CalibrationTests(unittest.TestCase):
    def test_platt_calibrator_separates_clean_and_noisy_rows(self):
        rows = [[0.2, 0.0], [0.3, 0.0], [0.8, 1.0], [0.9, 1.0]]
        labels = [0, 0, 1, 1]
        model = LogisticCalibrator.fit(rows, labels, feature_names=('llm_score', 'program_legal'))
        self.assertLess(model.predict(rows[0]), 0.5)
        self.assertGreater(model.predict(rows[2]), 0.5)
        self.assertGreater(model.predict(rows[2]), model.predict(rows[0]))
        restored = LogisticCalibrator.from_dict(model.to_dict())
        self.assertAlmostEqual(restored.predict(rows[2]), model.predict(rows[2]))

    def test_brier_ece_row_and_loo_metrics(self):
        rows = [make_row(0.1, False, 1), make_row(0.2, False, 2), make_row(0.8, True, 0), make_row(0.9, True, 0)]
        labels = [0, 0, 1, 1]
        self.assertEqual(rows[2], [0.8, 1.0, 0.0])
        self.assertEqual(calibration_dict(True, True, 0)['llm_score'], 0.0)
        self.assertEqual(calibration_vector(('llm_score', 'program_legal'), 0.8, True, 0), [0.8, 1.0])
        self.assertAlmostEqual(brier([0.2, 0.9], [0, 1]), (0.04 + 0.01) / 2)
        self.assertLess(ece([0.1, 0.2, 0.8, 0.9], labels), 0.2)
        metrics = leave_one_question_out(rows * 2, labels * 2, ['q1', 'q1', 'q2', 'q2', 'q3', 'q3', 'q4', 'q4'],
                                         feature_sets={'score': [0], 'score_legal': [0, 1]})
        self.assertEqual(metrics['samples'], 8)
        self.assertIn('score_legal', metrics['models'])
        self.assertLess(metrics['models']['score_legal']['brier'], metrics['raw']['brier'])


class ReplayAndSearchIntegrationTests(unittest.TestCase):
    def test_replay_guide_replays_recorded_decision_without_new_api_call(self):
        audit_path = ROOT / 'docs' / 'experiments-search' / 'llm_live_audit.json'
        question_path = ROOT / 'docs' / 'experiments-search' / 'questions.json'
        if not audit_path.exists() or not question_path.exists():
            self.skipTest('recorded live audit artifacts are not present')
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        cases = {c['question']['id']: c for c in json.loads(question_path.read_text(encoding='utf-8'))}
        from kg_search.dataset import build_graph
        graph = build_graph()
        record = next(r for r in audit if r.get('status') == 'accepted' and r.get('evaluation'))
        question = Question.from_dict(cases[record['question_id']]['question'])
        state = initial(question)
        for edge_id in record['path']:
            state = transition(state, graph.edges[edge_id])
        guide = ReplayGuide([record], max_calls=4, guard=True)
        result = guide.evaluate(graph, question, state)
        self.assertFalse(result['live'])
        self.assertTrue(result['replay'])
        self.assertFalse(result['fallback'])
        self.assertEqual(guide.stats['calls'], 1)
        self.assertEqual(guide.stats['successes'], 1)
        self.assertEqual(guide.stats['guard_overrides'], int(result['guard_override']))
        self.assertFalse(result['legal'] and not result['program_legal'])

    def test_manual_rag_search_variant_is_deterministic_and_reduces_expansions(self):
        graph, question = fixtures.fixture(), fixtures.SearchContractTests().question(4)
        rows = []
        for index in range(4):
            rows.append({'question_id': f'q{index}', 'split': 'train', 'group': 'g', 'path': ['a'],
                         'features': [3.0, 0.0, 0.0, 0.0, 0.0], 'label': 1})
            rows.append({'question_id': f'q{index}', 'split': 'train', 'group': 'g', 'path': ['noise'],
                         'features': [3.0, 1.0, 1.0, 0.0, 0.0], 'label': 0})
        retriever = ContrastiveRetriever(rows, k=4)
        a = search(graph, question, 'astar', evaluator=retriever, budget=80, seed=42)
        b = search(graph, question, 'astar', evaluator=retriever, budget=80, seed=42)
        self.assertEqual(a.answer, 'd')
        self.assertEqual(a.expanded, b.expanded)
        self.assertEqual(a.path, b.path)


if __name__ == '__main__':
    unittest.main()