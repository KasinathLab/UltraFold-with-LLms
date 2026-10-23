"""Scientific input and layout checks for the reusable structure renderer."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import render_structure_comparison as R


class RendererChecks(unittest.TestCase):
    def test_extended_brackets_preserve_crossing_pairs(self):
        self.assertEqual(R.parse_dot_bracket('([A.)]a.', 8), ((0, 4), (1, 5), (2, 6)))
        for malformed in ['((..)', '(..].', '..x..']:
            with self.assertRaises(ValueError):
                R.parse_dot_bracket(malformed, len(malformed))

    def test_pair_numbering_and_partner_validation(self):
        self.assertEqual(R.validate_pairs([[1, 8], [2, 7]], 8, 1), ((0, 7), (1, 6)))
        for invalid in [[[0, 8]], [[3, 2]], [[0, 7], [0, 6]], [[0, 7], [0, 7]], [[True, 7]]]:
            with self.assertRaises(ValueError):
                R.validate_pairs(invalid, 8)

    def test_scaffold_is_maximum_nested_subset(self):
        pairs = ((0, 6), (1, 9), (2, 5), (3, 8), (4, 7))
        def nested(candidate):
            return not any(i < k < j < l or k < i < l < j for (i, j), (k, l) in itertools.combinations(candidate, 2))
        optimum = max(len(subset) for count in range(len(pairs) + 1)
                      for subset in itertools.combinations(pairs, count) if nested(subset))
        chosen = R.nested_scaffold(pairs, 10)
        self.assertTrue(nested(chosen))
        self.assertEqual(len(chosen), optimum)
        self.assertTrue(set(chosen) <= set(pairs))

    def test_naview_uses_first_n_coordinates(self):
        import RNA
        coords, scaffold, engine = R.layout(((0, 8), (1, 7), (2, 6)), 9)
        native = RNA.naview_xy_coordinates('(((...)))')
        expected = np.array([(native[i].X, native[i].Y) for i in range(9)])
        np.testing.assert_allclose(coords, expected)
        self.assertEqual(engine, 'naview')
        self.assertEqual(len(scaffold), 3)
        self.assertFalse(np.array_equal(coords[-1], [native[9].X, native[9].Y]))

    def test_crossing_pairs_are_all_drawn_after_scaffold_selection(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        pairs = ((0, 8), (1, 9), (2, 7))
        coords, scaffold, _ = R.layout(pairs, 10)
        self.assertLess(len(scaffold), len(pairs))
        fig, ax = plt.subplots()
        try:
            R.draw_structure(ax, 'ACGUACGUAC', pairs, None, coords, scaffold, 0)
            # First collection is the backbone; subsequent line collections are exact pairs.
            pair_count = sum(len(collection.get_segments()) for collection in list(ax.collections)[1:]
                             if isinstance(collection, LineCollection))
            self.assertEqual(pair_count, len(pairs))
        finally:
            plt.close(fig)

    def test_ct_identity_and_reciprocity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'example.ct'
            text = '4 example\n1 A 0 2 4 1\n2 C 1 3 0 2\n3 G 2 4 0 3\n4 U 3 0 1 4\n'
            path.write_text(text)
            self.assertEqual(R.parse_ct(path, 'ACGU'), ((0, 3),))
            with self.assertRaises(ValueError):
                R.parse_ct(path, 'UCGU')
            path.write_text(text.replace('4 U 3 0 1 4', '4 U 3 0 0 4'))
            with self.assertRaises(ValueError):
                R.parse_ct(path, 'ACGU')

    def test_empty_prediction_is_not_replaced_with_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            path.write_text(json.dumps({'pair_index_base': 1, 'rnas': [dict(
                id='example', sequence='ACGUACGU', reference={'pairs': [[1, 8]]},
                predictions=[{'model': 'empty', 'input': 'sequence', 'pairs': []}])]}))
            page = R.load_manifest(path)[0]
            self.assertEqual(page.predictions[0].pairs, ())
            score = R.metrics(page.predictions[0].pairs, page.reference.pairs)
            self.assertEqual((score['f1'], score['fn']), (0., 1))
            with self.assertRaises(ValueError):
                R.load_manifest(path, models=['missing'])
            with self.assertRaises(ValueError):
                R.load_manifest(path, conditions=['measured'])


if __name__ == '__main__':
    unittest.main()
