"""Recalculate the nine within-sample agreement measures and verify the tables.
Usage: python -X utf8 analysis/reproduce_agreement.py
Requires openpyxl, ESM_2 and ESM_4 in data/ or beside this script. No model or network calls.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import json
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
BASE = HERE if (HERE / "ESM_2_Citation_and_Logical_Relations.xlsx").is_file() else HERE.parent / "data"
NONE = 'No relation'
LABELS = ['Adoption', 'Extension', 'Corroboration', 'Qualification', 'Challenge', 'Complementarity', NONE]
SOURCES = ['Coder A', 'Coder B', 'Workflow']
METHODS = ['Any relation', 'Principal label', 'Type if both positive']


def table(book, sheet, offset=1):
    return list(book[sheet].values)[offset:]


def kappa(x, y):
    """Cohen's nominal kappa, with each sampled pair counted once."""
    assert len(x) == len(y) and len(x) > 0
    n = len(x)
    same = sum(a == b for a, b in zip(x, y))
    nx, ny = Counter(x), Counter(y)
    product = sum(nx[k] * ny[k] for k in nx)
    expected = product / (n * n)
    score = (n * same - product) / (n * n - product) if product < n*n else None
    return same, n, same / n, expected, score


def analyze(rows):
    metrics, matrices = [], []
    for i, j in combinations(range(3), 2):
        name = SOURCES[i] + ' vs ' + SOURCES[j]
        pairs = [(r[7+i], r[7+j]) for r in rows]
        assert all(x in LABELS and y in LABELS for x, y in pairs)
        counts = Counter(pairs)
        for label in LABELS:
            cells = [counts[label, other] for other in LABELS]
            matrices.append([name, label, *cells, sum(cells)])
        inputs = [[(x != NONE, y != NONE) for x, y in pairs], pairs,
                  [(x, y) for x, y in pairs if x != NONE and y != NONE]]
        for method, data in zip(METHODS, inputs):
            metrics.append([name, method, *kappa(*zip(*data))])
    groups = []
    for group, f in [
        ('Workflow positive', lambda r: r[9] != NONE),
        ('Workflow negative', lambda r: r[9] == NONE),
        ('Negative with direct citation', lambda r: r[9] == NONE and r[6] == 'Yes'),
        ('Negative without direct citation', lambda r: r[9] == NONE and r[6] == 'No')]:
        items = [r for r in rows if f(r)]
        yes = sum(r[7] != NONE and r[8] != NONE for r in items)
        no = sum(r[7] == r[8] == NONE for r in items)
        groups.append([group, len(items), yes, no, len(items)-yes-no])
    labels = []
    for label in LABELS:
        sub = [r for r in rows if r[9] == label]
        labels.append([label, len(sub), sum(r[7] == label for r in sub),
                       sum(r[8] == label for r in sub), sum(r[7] == r[8] == label for r in sub),
                       sum(r[7] == r[8] != label for r in sub), sum(r[7] != r[8] for r in sub)])
    return {'Agreement': metrics, 'Cross-tabs': matrices, 'Presence': groups, 'By category': labels}


def main():
    book = load_workbook(next(BASE.glob('ESM_4_*.xlsx')), read_only=True, data_only=True)
    src = load_workbook(next(BASE.glob('ESM_2_*.xlsx')), read_only=True, data_only=True)
    allrows = table(src, 'All pairs', 2)
    accepted = {(r[1], r[2]): r for r in allrows if r[12].startswith('Accepted')}
    assert len(allrows) == 3675 and len(accepted) == 3657
    rows = table(book, 'Decisions')
    assert len(rows) == len(set((r[1], r[2]) for r in rows)) == 220
    for col in [3, 4]:
        assert len({r[col] for r in rows}) == 220
    strata = Counter()
    for r in accepted.values():
        strata[(r[0], r[4] or ('Negative, cited' if r[8] == 'Yes' else 'Negative, uncited'))] += 1
    sample = Counter()
    for r in rows:
        w = accepted[(r[1], r[2])]
        assert (w[0], w[4] or NONE, w[8]) == (r[0], r[9], r[6])
        assert r[5] == (w[4] or ('Negative, cited' if w[8] == 'Yes' else 'Negative, uncited'))
        for label, direction in zip(r[7:10], r[10:13]):
            assert (direction == 'Neither' if label == NONE else direction == 'Symmetric'
                    if label == 'Complementarity' else direction in ('1 to 2', '2 to 1'))
        sample[r[0], r[5]] += 1
    assert len(sample) == len(strata) == 24
    for topic, layer, size, n, fraction in table(book, 'Sampling'):
        assert strata[topic, layer] == size and sample[topic, layer] == n and abs(fraction-n/size) < 1e-10
    results = analyze(rows)
    for sheet, calculated in results.items():
        reported = table(book, sheet)
        assert len(reported) == len(calculated)
        for r, v in zip(reported, calculated):
            assert len(r) == len(v)
            for a, b in zip(r, v):
                assert abs(a-b) < 1e-10 if isinstance(b, float) else a == b, (sheet, a, b)
    mapping = {(r[1], r[2], coder): r[i] for r in rows for coder, i in [('A', 7), ('B', 8)]}
    evidence = table(book, 'Evidence ZH')
    assert len(evidence) == len(mapping) == 440
    for r in evidence:
        assert mapping.pop((r[0], r[1], r[2])) == r[4] and all(r)
    assert not mapping
    print(json.dumps(results, indent=2, ensure_ascii=False))
    book.close()
    src.close()


if __name__ == '__main__':
    main()
