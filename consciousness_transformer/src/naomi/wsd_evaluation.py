"""Shared SemCor split, annotation eligibility and lexical baseline definitions."""
import hashlib
from functools import lru_cache

from nltk.corpus import wordnet as wn


def bucket(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%10


def fold(key):
    n=bucket(key)
    return 'train' if n<7 else 'dev' if n<9 else 'holdout'


def trainable(row):
    return row['gold'] in row['senses'] and all(
        bucket('reserved:'+row[key])>=2 for key in ('lemma','gold_lemma'))


@lru_cache(maxsize=65536)
def wordnet_count(lemma, sense):
    return max((l.count() for l in wn.synset(sense).lemmas()
                if l.name().lower()==lemma.lower()),default=0)
