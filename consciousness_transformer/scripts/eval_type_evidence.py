"""Replay frozen reader outputs with controlled source trust and actual bank coverage."""
import argparse
import json
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import torch
from nltk.corpus import wordnet as wn
from naomi.controlled_prose import ControlledProseSession
from naomi.decoder import NaomiDecoder
from naomi.semantic_goal_loop import SemanticGoalLoop
from naomi.type_evidence import TypeClaim
from nsm_ct.ground.usvs import load_usvs


def bank_index(words, grounding):
    # Reconstruct the serialized builder gloss to identify an exact WordNet sense.
    trees = pickle.loads((ROOT/'runs/naomi_mind/fact_bank.pkl').read_bytes())['trees']
    records = {t.sentence.lower(): i for i,t in enumerate(trees)}
    by_word = defaultdict(list)
    for word in sorted(words):
        for syn in wn.synsets(word, pos='n'):
            lemma = syn.lemma_names()[0].replace('_', ' ')
            gloss = re.sub(r'\([^)]*\)', '', syn.definition()).split(';')[0].strip().strip('.')
            key = ' '.join(f'{lemma} means {gloss} .'.lower().split())
            if key not in records:
                continue
            ancestry = set(syn.closure(lambda s: s.hypernyms())) | {syn}
            for kind in ('room', 'container', 'object'):
                if wn.synset(grounding['kind_senses'][kind]) in ancestry:
                    by_word[word].append(TypeClaim(word, kind, 'bank', f'{records[key]}:{syn.name()}'))
                    break
    return by_word, len(trees)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('replay', type=Path)
    parser.add_argument('--typed-bank', type=Path)
    args = parser.parse_args()
    rows = json.loads(args.replay.read_text())['rows']
    grounding = json.loads((ROOT/'data/thought_loop/semantic_goal_grounding.json').read_text())
    words = {f[r] for row in rows for f in row['predicted_facts'] for r in ('source','target')}
    if args.typed_bank:
        from naomi.typed_fact_bank import TypedFactBank
        typed = TypedFactBank.load(args.typed_bank)
        index = defaultdict(list)
        for claim in typed.claims(words):
            index[claim.entity].append(claim)
        size = len(typed.data['types'])
    else:
        index, size = bank_index(words, grounding)
    torch.set_num_threads(2)
    u = load_usvs(str(ROOT/'data/usvs'))
    path = ROOT/'runs/thought_loop/semantic_goal_shared'
    session = ControlledProseSession(None,None,SemanticGoalLoop.load(path/'model.pt').eval(),u,
        json.loads((path/'results.json').read_text())['axes'],{},grounding,NaomiDecoder.load(usvs=u))
    counts = defaultdict(Counter)
    for row in rows:
        facts, query = row['predicted_facts'], row['live']['query']
        gold_types = {f[r]:f[r+'_kind'] for f in row['gold_facts'] for r in ('source','target')}
        entities = {f[r] for f in facts for r in ('source','target')}
        oracle = [TypeClaim(e,k,'oracle',e) for e,k in gold_types.items()]
        real = [c for e in sorted(entities) for c in index[e]]
        arms = [
            ('off', [], None), ('reader_fusion', [], {'reader':0.5}),
            ('oracle', oracle, {'reader':0.5,'oracle':1}),
            ('bank', real, {'reader':0.5,'bank':0.75})]
        if args.typed_bank:
            from dataclasses import replace
            cautious = [replace(c, confidence=0.5) if c.kind == 'object' else c for c in real]
            arms.append(('weak_object_default', cautious, {'reader':0.5,'bank':0.75}))
        for arm, claims, weights in arms:
            result = session.solve(facts,query,type_claims=claims,source_weights=weights)
            if arm == 'off' and result['answer'] != row['live']['answer']:
                raise ValueError('frozen replay mismatch')
            group = 'abstentions' if row['gold'] is None else 'supported'
            counts[arm][group] += int(result['answer']==row['gold'])
    print(json.dumps(dict(records=size,covered={e:[c.record for c in claims] for e,claims in index.items() if claims},
                          entities=len(words),correct=counts),indent=2))

if __name__ == '__main__':
    main()
