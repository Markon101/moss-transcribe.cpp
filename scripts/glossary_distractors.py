"""Stress a review glossary with similar spellings from RxNorm. No clinical use."""
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from score_asr import words

base = Path(__file__).resolve().parents[1] / '.cache'


def grams(term):
    compact = ''.join(words(term))
    return Counter(compact[i:i+2] for i in range(len(compact)-1))


def main():
    path = base / 'rx/source.zip'
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != 'aed29ece757239fb5fab943ae4ac779576b781c13631b497ad0f370885389487':
            raise ValueError('need pinned RxNorm Current Prescribable Content 2026-12-07')
    targets = json.loads((base/'asr/drugs/glossary.json').read_text())
    pool = set()
    with zipfile.ZipFile(path) as archive, archive.open('rrf/RXNCONSO.RRF') as f:
        for line in f:
            fields = line.decode().rstrip().split('|')
            if fields[1]=='ENG' and fields[11]=='RXNORM' and fields[12] in ('IN','BN') and fields[16]=='N':
                pool.add(fields[14].casefold())
    (base/'rx/full.json').write_text(json.dumps(sorted(pool),indent=2)+'\n')
    unused = {t:grams(t) for t in pool-set(targets) if 6<=len(t)<=55}
    expanded = set(targets)
    for term in targets:
        query = grams(term)
        def overlap(t):
            g = unused[t]
            return 2*(query & g).total()/(query.total()+g.total())
        expanded.update(sorted(unused,key=lambda t:(-overlap(t),t))[:5])
    print('distinct source terms',len(pool),'targets in source',len(pool.intersection(targets)),
          'expanded challenge',len(expanded))
    (base/'rx/expanded.json').write_text(json.dumps(sorted(expanded),indent=2)+'\n')


if __name__ == '__main__':
    main()
