"""Score one complete ASR run against a frozen English JSONL manifest."""
import argparse
import json
import math
import re
from collections import defaultdict


def rows(path):
    result = {}
    with open(path, encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in result:
                raise ValueError(f"invalid or duplicate id {key!r}")
            result[key] = row
    if not result:
        raise ValueError("empty input")
    return result


def words(text):
    return re.findall(r"\w+", text.casefold().replace("’", "").replace("'", ""))


def distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        curr = [i]
        for j, b in enumerate(hyp, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j-1] + (a != b)))
        prev = curr
    return prev[-1]


def positive(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
        raise ValueError(f"expected positive measurement, got {x!r}")
    return x


def score(refs, runs):
    if refs.keys() != runs.keys():
        raise ValueError("missing or unexpected run IDs")
    groups = defaultdict(list)
    for key, ref in refs.items():
        run = runs[key]
        if run.get("status") != "ok":
            raise ValueError(f"unsuccessful run for {key}")
        r, h = words(ref["reference"]), words(run["text"])
        terms = ref.get("terms", [])
        if not isinstance(terms, list):
            raise ValueError("terms must be a list")
        hits = 0
        for term in terms:
            t = term.casefold()
            pattern = re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)")
            if not t.strip() or not pattern.search(ref["reference"].casefold()):
                raise ValueError(f"invalid reference term for {key}")
            hits += bool(pattern.search(run["text"].casefold()))
        groups[ref["condition"]].append((r, h, distance(r, h), len(terms), hits,
                                         positive(ref["seconds"]), run))
    report = {}
    for name, group in groups.items():
        n = sum(len(x[0]) for x in group)
        errors = sum(x[2] for x in group)
        terms = sum(x[3] for x in group)
        wall = [x[6].get("wall_s") for x in group]
        rss = [x[6].get("peak_rss_mib") for x in group]
        report[name] = dict(clips=len(group), words=n, errors=errors,
                            wer=errors/n if n else None,
                            silence_words=sum(len(x[1]) for x in group if not x[0]),
                            term_hits=sum(x[4] for x in group), terms=terms,
                            rtfx=None if None in wall else
                            sum(x[5] for x in group)/sum(map(positive, wall)),
                            peak_rss_mib=None if None in rss else max(map(positive, rss)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("results")
    args = parser.parse_args()
    print(json.dumps(score(rows(args.manifest), rows(args.results)), indent=2))
