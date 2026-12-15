"""Inspect passage-only encoder proposals for the joint-reading development fixtures."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from naomi.reader import Reader
from naomi.tree import walk


def main():
    torch.set_num_threads(2)
    encoder = Reader(use_parser=False)._get_encoder()
    fixtures = json.loads((ROOT/'data/thought_loop/joint_readings.json').read_text())
    reports = []
    for case in fixtures:
        passage = case['passage']
        proposals = []
        for proposal in encoder.propose(passage, k=8):
            arcs = []
            for node, _, parent in walk(proposal.tree.root):
                if node.token_index is not None:
                    arcs.append(dict(token=node.token, index=node.token_index, role=node.rel,
                                     parent=parent.token_index if parent else None,
                                     senses=node.senses, selected=node.sense))
            proposals.append(dict(score=proposal.score, arcs=sorted(arcs,key=lambda a:a['index'])))
        reports.append(dict(passage=passage, proposals=proposals))
    out = ROOT/'dev/reports/JOINT_PROPOSALS.json'
    out.write_text(json.dumps(reports,indent=2))
    for case in reports:
        print(case['passage'])
        for proposal in case['proposals']:
            print([(a['token'],a['parent'],a['role']) for a in proposal['arcs']])


if __name__ == '__main__':
    main()
