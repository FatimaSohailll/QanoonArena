"""Saved-result dashboard checks, without models or monitoring receipts."""
import csv
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.monitoring import dashboard
from agent.monitoring.common import VERSIONS, config
from agent.monitoring.dashboard import comparison, write_webpage
from agent.monitoring.result_data import load_results
from harness.metrics import aggregate


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = config()
        (self.root / self.cfg['paths']['results_dir']).mkdir()

    def run_files(self, version='M0A0', seed=13, group='G06'):
        config_id = version[:2] + '+' + version[2:]
        stem = self.root / self.cfg['paths']['results_dir'] / f'{group}_{config_id}_dev_s{seed}'
        stem.with_suffix('.json').write_text(json.dumps(dict(
            group_id=group, config=config_id, seed=seed, split='dev', backend='hf')))
        rows = []
        for turn, tokens, latency in [(1, 100, 1000), (3, 300, 3000)]:
            rows.append(dict(group_id=group, config=config_id, seed=seed, split='dev',
                             session_id='FIX-1', turn=turn, correct=1,
                             cite_precision=1, cite_recall=1, abstain_expected=0, abstained=0,
                             memory_recall=1, tokens_in=tokens, tokens_out=tokens // 10,
                             latency_ms=latency, ungrounded_cites=0))
        with stem.with_suffix('.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        predictions = [dict(session_id='FIX-1', turn=turn,
                            answer=dict(citations=['PPC-302' if turn == 1 else 'PPC-999']),
                            retrieved=['PPC-302']) for turn in (1, 3)]
        # Ungraded context must not affect any of the dashboard's metrics.
        predictions.insert(1, dict(session_id='FIX-1', turn=2,
                                   answer=dict(citations=['PPC-1000'] * 50), retrieved=[],
                                   tokens_in=100000, tokens_out=100000, latency_ms=100000))
        stem.with_suffix('.pred.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in predictions))
        return stem, rows

    def test_fixed_seeds_group_scored_turns_and_official_score(self):
        baseline_rows = None
        for version in VERSIONS:
            for seed in self.cfg['seeds']:
                _, baseline_rows = self.run_files(version, seed)
        self.run_files(seed=999)
        self.run_files(group='G06M24')
        records, scores = load_results(self.root, 'G06', 'dev', self.cfg)
        expected = aggregate(baseline_rows, self.cfg['scoring']['weights'], 220)['score']
        for row in comparison(records, scores):
            self.assertEqual(row['seeds'], [13, 42, 2026])
            self.assertEqual(row['n_turns'], 6)
            self.assertEqual(row['score'], expected)
            self.assertEqual(row['tokens'], 220)
            self.assertEqual(row['speed'], 2)
            self.assertEqual(row['wrong_citations'], 50)

    def test_missing_runs_are_unavailable_not_zero(self):
        self.run_files()
        records, scores = load_results(self.root, 'G06', 'dev', self.cfg)
        missing = next(row for row in comparison(records, scores) if row['version'] == 'M2A2')
        self.assertEqual(missing['seeds'], [])
        for metric in ['score', 'tokens', 'speed', 'wrong_citations']:
            self.assertIsNone(missing[metric])

    def test_missing_predictions_preserve_costs_but_not_citation_rate(self):
        stem, _ = self.run_files()
        stem.with_suffix('.pred.jsonl').unlink()
        records, scores = load_results(self.root, 'G06', 'dev', self.cfg)
        row = comparison(records, scores)[0]
        self.assertEqual(row['tokens'], 220)
        self.assertEqual(row['speed'], 2)
        self.assertIsNone(row['wrong_citations'])

    def test_no_baseline_does_not_invent_efficiency_or_score(self):
        self.run_files('M2A2')
        records, scores = load_results(self.root, 'G06', 'dev', self.cfg)
        row = next(row for row in comparison(records, scores) if row['version'] == 'M2A2')
        self.assertEqual(row['tokens'], 220)
        self.assertIsNone(row['score'])

    def test_mismatched_predictions_are_rejected(self):
        stem, _ = self.run_files()
        stem.with_suffix('.pred.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'Missing prediction'):
            load_results(self.root, 'G06', 'dev', self.cfg)

    def test_mock_run_cannot_be_presented_as_hf(self):
        stem, _ = self.run_files()
        manifest = json.loads(stem.with_suffix('.json').read_text())
        manifest['backend'] = 'mock'
        stem.with_suffix('.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'metadata'):
            load_results(self.root, 'G06', 'dev', self.cfg)

    def test_static_page_keeps_real_zero_and_missing_data_distinct(self):
        self.run_files()
        records, scores = load_results(self.root, 'G06', 'dev', self.cfg)
        records['M0A0'][1]['cited_sections'] = ['PPC-302']
        summary = comparison(records, scores)
        self.assertEqual(summary[0]['wrong_citations'], 0)
        path = self.root / 'dashboard.html'
        write_webpage(path, group='G06', backend='hf', split='dev', cfg=self.cfg,
                      versions=VERSIONS, traces=[], scores=scores, summary=summary,
                      note='A < B & missing data')
        text = path.read_text()
        self.assertEqual(text.count('class="panel"'), 4)
        self.assertEqual(text.count('<table>'), 1)
        self.assertIn('0.00%', text)
        self.assertIn('Unavailable', text)
        self.assertIn('A &lt; B &amp; missing data', text)
        for removed in ['<nav', '<input', '<select', 'fetch(', 'trace-list', 'src="http']:
            self.assertNotIn(removed, text)
        self.assertNotIn('__MONITORING_DATA__', text)

    def test_results_command_writes_to_root_dashboard(self):
        self.run_files()
        with patch.object(dashboard, 'ROOT', self.root), contextlib.redirect_stdout(io.StringIO()):
            dashboard.main(['--group', 'G06', '--split', 'dev', '--source', 'results'])
        for extension in ['html', 'md', 'png']:
            self.assertTrue((self.root / f'dashboard/G06_hf_dev.{extension}').is_file())
        self.assertFalse((self.root / 'agent/monitoring/artifacts').exists())


if __name__ == '__main__':
    unittest.main()
