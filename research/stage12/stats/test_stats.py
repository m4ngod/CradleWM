"""Use only synthetic metric rows. Run with python -B -m stats.test_stats."""
import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from . import analyze, PRIMARY, DEVICES


def fixture():
    for g in range(16):
        for c in 'ABC':
            for d, kind in enumerate(DEVICES):
                for a in ('full', *PRIMARY, 'h', 'extra'):
                    mae = 0.0 if a == 'extra' else 0.5 if a == 'full' else 0.75
                    if (d >= 4 or c == 'C') and a == 'full':
                        mae = 50.0
                    yield dict(group=g, context=c, kind=kind, device=d,
                               arm=a, mae=mae, hit=d % 2, adopted=1)


class Check(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.folder.cleanup)
        self.data = list(fixture())

    def run_stats(self):
        return analyze(self.data, self.folder.name)

    def test_primary_and_balance(self):
        result = self.run_stats()
        self.assertEqual(len(result['flags']), 288)
        self.assertEqual(len(result['primary']), 10)
        for comparison in result['primary']:
            self.assertEqual(comparison['n'], 128)
            self.assertEqual(comparison['win'], 1)
            self.assertEqual(comparison['lo'], -.25)
            self.assertEqual(comparison['hi'], -.25)
        ab = next(q for q in result['rates'] if q['context'] == 'AB' and q['kind'] == 'transfer')
        self.assertEqual(ab['strict_count'], 128)
        self.assertEqual(ab['adopted'], 1)
        self.assertEqual(ab['both'], 1)
        self.assertEqual(len(result['means']), 4 * 3 * 13)
        self.assertEqual(result, analyze(reversed(self.data), self.folder.name))
        for name, table in result.items():
            with (Path(self.folder.name)/(name + '.csv')).open(encoding='utf8', newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(table))

    def test_thresholds_and_controls(self):
        for r in self.data:
            if r['group'] != 0 or r['context'] != 'A':
                continue
            if r['arm'] == 'full':
                r['mae'] = .45
                r['adopted'] = int(r['device'] != 3)
            elif r['arm'] == 'closed':
                r['mae'] = .50 if r['device'] != 1 else .49
            elif r['arm'] == 'h' and r['device'] == 2:
                r['mae'] = .4
            elif r['arm'] == 'wrongop' and r['device'] == 4:
                r['mae'] = .47
        rows = self.run_stats()['flags'][:5]
        self.assertEqual([tuple(r[q] for q in ('R','P','both','strict')) for r in rows],
                         [(1,1,1,1), (0,1,0,0), (1,1,1,0), (0,0,0,0), (1,0,0,0)])

    def test_clusters(self):
        for r in self.data:
            # Equal and opposite changes within paired contexts must cancel.
            if r['arm'] == 'closed':
                r['mae'] = (.25 if r['context'] == 'A' else .75)
            if r['arm'] == 'scratch':
                r['mae'] = r['group'] / 16
        q, alt = self.run_stats()['primary'][:2]
        self.assertEqual((q['lo'],q['hi'],q['win']), (0.,0.,0))
        draws = np.random.default_rng(120713).integers(0, 16, size=(20000,16))
        expected = np.quantile(.5 - draws.mean(1) / 16, [.0025,.9975], method='linear')
        np.testing.assert_array_equal([alt['lo'],alt['hi']], expected)

    def test_malformed(self):
        for k, bad in [('group',16),('device',.5),('kind','simple'),('hit',-1),
                       ('mae', math.nan),('mae',math.inf),('adopted',2),('arm','')]:
            with self.subTest(field=k, value=bad), self.assertRaises(ValueError):
                analyze([dict(self.data[0], **{k:bad}),*self.data[1:]], self.folder.name)
        for rows in (self.data[:-1], self.data + [self.data[0]],
                     [r for r in self.data if r['arm'] != 'paired']):
            with self.assertRaises(ValueError):
                analyze(rows, self.folder.name)


if __name__ == '__main__':
    unittest.main()
