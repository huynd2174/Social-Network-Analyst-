"""Exercise the self-contained notebook without depending on Jupyter or an API."""
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

os.environ.setdefault('MPLBACKEND', 'Agg')
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks' / '00_complete_analysis.ipynb'


def cells():
    for cell in json.loads(NOTEBOOK.read_text(encoding='utf8'))['cells']:
        if cell['cell_type'] == 'code':
            yield ''.join(cell['source'])


def example():
    labels = dict(A='Artist', B='Artist', G='Group', I='Artist', C='Company')
    pairs = [('A', 'C'), ('B', 'C'), ('G', 'C'), ('A', 'G'), ('A', 'G')]
    return dict(nodes={key: {'label': label} for key, label in labels.items()},
                edges=[dict(source=a, target=b, type='MANAGED_BY' if b == 'C' else 'MEMBER_OF')
                       for a, b in pairs])


class TestAffiliations(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = {}
        for source in cells():
            definitions = [node for node in ast.parse(source).body
                           if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
            if source.startswith('from collections'):
                exec(source, cls.env)
            else:
                exec(compile(ast.Module(definitions, type_ignores=[]), str(NOTEBOOK), 'exec'), cls.env)

    def test_weighting_duplicates_and_isolate(self):
        persons, triples, report = self.env['audit'](example())
        graph, _ = self.env['project'](persons, triples)
        self.assertEqual(report['duplicates'], 1)
        self.assertEqual(graph['A']['G'], dict(baseline=2, adjusted=1.5))
        self.assertEqual(graph['A']['B']['adjusted'], 0.5)
        self.assertEqual(graph.degree('I'), 0)
        self.assertEqual(graph.degree('B', weight='adjusted'), 1)

    def test_reject_unknown_endpoint(self):
        data = example()
        del data['nodes']['C']
        with self.assertRaisesRegex(ValueError, 'Unknown endpoint'):
            self.env['audit'](data)

    def test_reject_reversed_membership(self):
        data = example()
        data['edges'][3].update(source='G', target='A')
        with self.assertRaisesRegex(ValueError, 'Invalid membership'):
            self.env['audit'](data)

    def test_ambiguous_input(self):
        with TemporaryDirectory() as d:
            for subdir in ('one', 'two'):
                folder = Path(d) / subdir
                folder.mkdir()
                (folder / self.env['FILENAME']).touch()
            with self.assertRaisesRegex(ValueError, 'found 2'):
                self.env['locate'](None, Path(d))

    def test_retrieval_cites_incoming_edges(self):
        records = example()
        graph, index = self.env['build_networkx_graph'](records['nodes'], records['edges'])
        result = self.env['answer_path'](graph, index, records['edges'], 'A', 'B')
        self.assertEqual(result['path'], ['A', 'C', 'B'])
        self.assertEqual([row['citation'] for row in result['facts']], ['#/edges/0', '#/edges/1'])
        self.assertEqual(result['facts'][1]['source'], 'B')
        self.assertEqual(result['facts'][1]['target'], 'C')

    def test_retrieval_abstains(self):
        records = example()
        graph, index = self.env['build_networkx_graph'](records['nodes'], records['edges'])
        for end in ('Unknown title', 'I', 'A', 'B'):
            result = self.env['answer_path'](graph, index, records['edges'], 'A', end, max_hops=1)
            self.assertFalse(result['facts'])
            self.assertNotIn('path', result)

    def test_small_world_excludes_isolates(self):
        g = self.env['nx'].path_graph(3)
        g.add_node(5)
        summary = self.env['analyze_small_world'](g, seed=42)
        self.assertEqual(summary['lcc_nodes'], 3)
        self.assertAlmostEqual(summary['mean_hops'], 4 / 3)
        self.assertEqual(summary['clustering'], 0)

    def test_snapshot_run_all(self):
        with TemporaryDirectory() as d:
            env = {}
            for index, source in enumerate(cells()):
                exec(source, env)
                if index == 0:
                    env.update(INPUT=ROOT / 'data' / env['FILENAME'], OUT=Path(d),
                               display=lambda *args: None)
            stats = json.loads((Path(d) / 'audit.json').read_text())
            ranks = env['pd'].read_csv(Path(d) / 'performers.csv')
            self.assertEqual(len(env['full']), stats['nodes'])
            self.assertAlmostEqual(env['full'].pagerank.sum(), 1.0)
            self.assertEqual(len(env['pd'].read_csv(Path(d) / 'top30.csv')), 30)
            self.assertEqual(len(env['pd'].read_csv(Path(d) / 'small_world.csv')), 4)
            self.assertTrue(env['full']['community'].notna().all())
            self.assertEqual(len(ranks) + stats['isolates'], stats['performers'])
            self.assertTrue(ranks['performer'].is_unique)
            for model in ('baseline', 'adjusted'):
                self.assertAlmostEqual(ranks[model].sum(), 1)
            self.assertTrue(ranks[['louvain', 'louvain_repeat', 'propagation']].notna().all().all())
            self.assertTrue((Path(d) / 'ranking_and_communities.png').read_bytes().startswith(b'\x89PNG'))
            self.assertEqual(len(env['pd'].read_csv(Path(d) / 'communities.csv')), 3)
