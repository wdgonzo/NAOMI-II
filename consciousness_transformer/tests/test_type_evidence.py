import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from naomi.type_evidence import TypeClaim, resolve_types


class TypeTrustTests(unittest.TestCase):
    def test_conflicts_and_scope(self):
        fact = dict(source='key', source_kind='object', target='box', target_kind='container')
        weak = TypeClaim('box','room','bank','gloss')
        strong = TypeClaim('box','room','local','assertion')
        unrelated = TypeClaim('hall','room','local','unused')
        weights = dict(reader=.6, bank=.4, local=.9)
        def resolve(claims):
            return resolve_types([fact],claims,weights)[0]
        self.assertEqual(resolve([weak]*10 + [unrelated]), {'key':'object','box':'container'})
        self.assertEqual(resolve([strong])['box'], 'room')
        revised = dict(fact, target_kind='object')
        untouched, _ = resolve_types([fact, revised], [unrelated], weights)
        self.assertEqual(untouched['box'], 'object')
        weights['local'] = .6
        self.assertIsNone(resolve([strong])['box'])

if __name__ == '__main__':
    unittest.main()
