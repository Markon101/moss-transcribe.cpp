"""Evaluate optional spelling suggestions after ASR. Never changes decoder text."""
import argparse
import json
import re
from functools import lru_cache

import numpy as np
from collections import Counter

from score_asr import distance, rows, words


def contains(text, term):
    return bool(re.search(r'(?<!\w)' + re.escape(term.casefold()) + r'(?!\w)', text.casefold()))


class Glossary:
    """Character counts give an upper bound on similarity before edit distance."""
    def __init__(self, terms):
        self.names = {t: ''.join(words(t)) for t in sorted(set(terms))}
        self.terms = [t for t,n in self.names.items() if len(n) >= 6]
        self.lengths = np.array([len(self.names[t]) for t in self.terms], dtype=np.int32)
        symbols = set(''.join(self.names.values()))
        self.counts = {c:np.zeros(len(self.terms),dtype=np.int32) for c in symbols}
        for i, term in enumerate(self.terms):
            for c,n in Counter(self.names[term]).items():
                self.counts[c][i]=n

    def rank(self, text):
        tokens = words(text)
        phrases = {' '.join(tokens[i:i+n]) for i in range(len(tokens))
                   for n in range(1, min(6,len(tokens)-i)+1)}
        ranked = {}
        for phrase in phrases:
            observed = phrase.replace(' ', '')
            k = np.maximum(len(observed),self.lengths)
            overlap = np.zeros_like(k)
            for c,n in Counter(observed).items():
                if c in self.counts:
                    overlap += np.minimum(n,self.counts[c])
            # No discarded term can reach the cutoff or prevent the margin.
            for i in np.flatnonzero(100*overlap >= 62*k):
                term = self.terms[i]
                value = (1-distance(self.names[term],observed)/int(k[i]),phrase)
                ranked[term] = max(ranked.get(term,(0.,'')),value)
        return [(v[0],t,v[1]) for t,v in ranked.items()]


@lru_cache(maxsize=2)
def index(terms):
    return Glossary(terms)


def suggestions(text, terms, exclude=None):
    """Return one review candidate at most. The score is a string similarity."""
    if not words(text):
        return None
    if any(t!=exclude and t.casefold() in text.casefold() and contains(text,t) for t in terms):
        return None
    candidates = [r for r in index(tuple(terms)).rank(text) if r[1]!=exclude]
    candidates.sort(reverse=True)
    if not candidates or candidates[0][0] < .72:
        return None
    if len(candidates)>1 and candidates[0][0]-candidates[1][0] < .10:
        return None
    similarity, candidate, span = candidates[0]
    return dict(candidate=candidate,span=span,similarity=round(similarity,3))


def evaluate(refs, results, glossary):
    if refs.keys()!=results.keys() or not refs:
        raise ValueError('incomplete run')
    stats = Counter()
    for key, row in results.items():
        if row['status']!='ok':
            raise ValueError(key)
        target = refs[key]['terms']
        if len(target)!=1:
            raise ValueError('expected exactly one target')
        term = target[0]
        stats['in_glossary'] += int(term in glossary)
        text = row['text']
        match = suggestions(text,glossary)
        if contains(text,term):
            stats['exact']+=1
        elif match is None:
            stats['abstained']+=1
        elif match['candidate']==term:
            stats['correct_suggestion']+=1
        else:
            stats['wrong_suggestion']+=1
        withheld = suggestions(text,glossary,exclude=term)
        stats['suggested_when_target_absent']+=int(withheld is not None)
        print(json.dumps(dict(id=key,target=term,review=match,withheld=withheld)))
    return dict(stats)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest')
    p.add_argument('results')
    p.add_argument('glossary')
    p.add_argument('--negative-results')
    args=p.parse_args()
    with open(args.glossary) as f:
        terms=sorted(set(json.load(f)))
    report=evaluate(rows(args.manifest),rows(args.results),terms)
    if args.negative_results:
        negatives=rows(args.negative_results)
        if not all(r['status']=='ok' for r in negatives.values()):
            raise ValueError('negative run failed')
        report.update(negative_count=len(negatives),
                      negative_suggestions=sum(suggestions(r['text'],terms) is not None for r in negatives.values()))
    print(json.dumps(report))
