"""Small contrast and ambiguity probes for the optional passage-only sense ranker."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from naomi.reader import Reader
from naomi.sense_alternatives import passage_alternatives


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence-checkpoint',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--contrast-panel', action='store_true')
    args=parser.parse_args()
    if args.evidence_checkpoint:
        from naomi.sense_evidence import SenseEvidence
        rank=SenseEvidence.load(args.evidence_checkpoint).rank_tree
    elif args.checkpoint:
        from naomi.context_senses import ContextSenseRanker
        rank=ContextSenseRanker.load(args.checkpoint).rank_tree
    else:
        rank=passage_alternatives
    reader = Reader(use_parser=False, cache_path=None)
    probes = [
        ('lounge', 'They entered the lounge.', 'lounge.n.02'),
        ('lounge', 'They sat on the lounge.', 'sofa.n.01'),
        ('lounge', 'They noticed the lounge.', None),
        ('bank', 'The river flooded the bank.', 'bank.n.01'),
        ('bank', 'The bank lent money.', 'depository_financial_institution.n.01'),
        ('bank', 'They saw the bank.', None),
        ('bat', 'The bat flew at night.', 'bat.n.01'),
        ('bat', 'The player swung the bat.', 'bat.n.05'),
        ('bat', 'They saw the bat.', None),
    ]
    if args.contrast_panel:
        probes = []
        for word, left, sense_a, right, sense_b in json.loads(
                (ROOT/'data/thought_loop/wsd_contrasts.json').read_text()):
            probes.extend([(word,left,sense_a),(word,right,sense_b),
                           (word,f'They mentioned the {word}.',None)])
    rows = []
    for lemma, passage, expected in probes:
        options = rank(reader.read(passage).tree)
        entry = next((o for o in options.values() if o['lemma']==lemma),
                     dict(lemma=lemma,ranked=[],selected=None))
        rows.append(dict(passage=passage, expected=expected, **entry))
    print(json.dumps(rows,indent=2))


if __name__ == '__main__':
    main()
