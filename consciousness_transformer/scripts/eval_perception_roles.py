"""Closed-panel evaluation of role families, not exhaustive lexical-sense correctness."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from naomi.perception_readings import perception_readings
from naomi.reader import _sense_space


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['development','evaluation'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    panel=json.loads((ROOT/'data/thought_loop/perception_role_panel.json').read_text())
    space=_sense_space()
    rows=[]
    for text, labels in panel[args.split]:
        trees=perception_readings(text,space)
        actual={('actor' if role=='agent' else role) for tree in trees for _,role,_ in tree.edges[2:]}
        expected=set(labels)
        rows.append(dict(text=text,expected=labels,predicted=sorted(actual),trees=len(trees),
                         missing=sorted(expected-actual),extra=sorted(actual-expected)))
    report=dict(split=args.split,n=len(rows),exact=sum(not r['missing'] and not r['extra'] for r in rows),
                missing=sum(len(r['missing']) for r in rows),extra=sum(len(r['extra']) for r in rows),rows=rows)
    args.out.write_text(json.dumps(report,indent=2))
    print(report['exact'],report['n'],report['missing'],report['extra'])


if __name__=='__main__':
    main()
