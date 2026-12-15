"""Export reproducible WSD training inputs and a matching trainer for a Colab runtime."""
import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import nltk

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('__init__.py','tree.py','types.py','context_senses.py','sparse_senses.py','wsd_evaluation.py')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'runs/wsd/semcor')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    archives=list(args.data.glob('*.json'))
    if len(archives)!=352:
        raise ValueError(f'expected all 352 SemCor shards before export, found {len(archives)}')
    tmp=args.out.with_suffix('.tmp')
    hashes={}
    sizes=Counter()
    modes=set()
    def add(z,name,content):
        hashes[name]=hashlib.sha256(content).hexdigest()
        z.writestr(name,content)
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for path in sorted(archives):
            raw=path.read_bytes()
            shard=json.loads(raw)
            if shard['split']=='holdout':
                continue
            sizes[shard['split']]+=1
            modes.add(shard.get('with_axes',False))
            add(z,'data/'+path.name,raw)
        if len(modes)!=1:
            raise ValueError('mixed feature types in export')
        for name in MODULES:
            add(z,'src/naomi/'+name,(ROOT/'src/naomi'/name).read_bytes())
        add(z,'scripts/train_context_senses.py',(ROOT/'scripts/train_context_senses.py').read_bytes())
        wordnet=Path(str(nltk.data.find('corpora/wordnet.zip')))
        add(z,'nltk_data/corpora/wordnet.zip',wordnet.read_bytes())
        z.writestr('manifest.json',json.dumps(dict(schema=1,corpus='SemCor',documents=sizes,
                       with_axes=modes.pop(),sha256=hashes),indent=2))
    with zipfile.ZipFile(tmp) as check:
        manifest=json.loads(check.read('manifest.json'))
        if any(hashlib.sha256(check.read(name)).hexdigest()!=digest for name,digest in manifest['sha256'].items()):
            raise ValueError('bundle verification failed')
    tmp.replace(args.out)
    print(args.out, args.out.stat().st_size,dict(sizes),hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
