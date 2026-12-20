"""Reconstruct review counts and label transitions from Online Resources 2 and 3."""
from pathlib import Path
from collections import Counter
import json
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
BASE = HERE if (HERE / "ESM_2_Citation_and_Logical_Relations.xlsx").is_file() else HERE.parent / "data"
NONE = 'No relation'


def read_rows(resource, sheet, skip):
    book = load_workbook(next(BASE.glob('ESM_%s_*.xlsx' % resource)), read_only=True)
    try:
        return list(book[sheet].values)[skip:]
    finally:
        book.close()


def aggregate(rows):
    result = Counter()
    matrix = Counter()
    for topic, a, b, matched, initial, review, revised, second, delta, terminal, source, final in rows:
        result['pairs'] += 1
        result[source.lower() + ('_negative' if final == NONE else '_positive')] += 1
        if source == 'Workflow':
            assert terminal == final
        if matched == 'Unmatched':
            assert initial is review is revised is second is delta is None
            result['unmatched'] += 1
            continue
        result['matched'] += 1
        if review == 'Accepted':
            assert initial == terminal and source == 'Workflow'
            assert revised is second is delta is None
            result['first_acceptance'] += 1
            continue
        assert review == 'Revise' and revised == terminal
        assert (second, source) in [('Accepted', 'Workflow'), ('Refer to human', 'Human')]
        result['revised'] += 1
        result['second_acceptance' if second == 'Accepted' else 'human_referral'] += 1
        calculated = ('Unchanged' if initial == revised else 'Gained' if initial == NONE
                      else 'Lost' if revised == NONE else 'Retyped')
        assert calculated == delta
        result[calculated.lower()] += 1
        result['category_changes'] += int(initial != revised)
        matrix[(initial, revised)] += 1
    return dict(result), matrix


def main():
    decisions = {(r[1], r[2]): (r[4] or NONE, 'Workflow' if r[12].startswith('Accepted') else 'Human')
                 for r in read_rows(2, 'All pairs', 2)}
    rows = read_rows(3, 'Pair records', 1)
    assert len(rows) == len(decisions) == len(set((r[1], r[2]) for r in rows))
    for r in rows:
        assert decisions[r[1], r[2]] == (r[11], r[10])
    keys = ('pairs matched unmatched first_acceptance revised second_acceptance human_referral '
            'gained lost retyped unchanged workflow_positive workflow_negative human_positive human_negative').split()
    reports = {}
    for row in read_rows(3, 'Flow', 1):
        topic = row[0]
        counts, matrix = aggregate([r for r in rows if r[0] == topic or topic == 'Total'])
        assert all(counts.get(k, 0) == v for k, v in zip(keys, row[1:]))
        reports[topic if topic != 'Total' else 'total'] = {k: counts.get(k, 0) for k in keys + ['category_changes']}
    _, transitions = aggregate(rows)
    table = read_rows(3, 'Label transitions', 0)
    labels = table[0][1:-1]
    reports['transitions'] = {}
    for row in table[1:-1]:
        reports['transitions'][row[0]] = {label: transitions[row[0], label] for label in labels}
        assert list(reports['transitions'][row[0]].values()) == list(row[1:-1])
    assert sum(transitions.values()) == table[-1][-1]
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
