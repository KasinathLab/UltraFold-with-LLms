"""Honor v3.1 observed-position masks before predicting or scoring base pairs."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH/'pseudoknot_decode_20261102_v1'))
from decode import crossed_pairs, decode


def reference(row):
    mask = row['score_mask']
    if len(mask) != row['length'] or set(mask) - {'0', '1'}:
        raise ValueError('Invalid scoring mask for ' + row['id'])
    valid = np.fromiter((base == '1' for base in mask), dtype=bool, count=len(mask))
    gold = {(i,j) for i,j in row['pairs'] if valid[i] and valid[j]}
    assert int(valid.sum()) == row['n_scored_positions']
    assert len(gold) == row['scored_pair_count']
    return valid, gold


def score_prediction(row, probabilities):
    valid, gold = reference(row)
    if not valid.any():
        return {'kind':'unscorable','scored_positions':0}
    matrix = np.asarray(probabilities).copy()
    assert matrix.shape == (len(valid),len(valid))
    # Remove unobserved endpoints before greedy decoding so an unscored
    # edge cannot occupy a partner and hide a scored pairing.
    matrix[~valid,:] = 0.
    matrix[:,~valid] = 0.
    predicted = decode(matrix, method='greedy')
    assert all(valid[i] and valid[j] for i,j in predicted)
    if not gold:
        return {'kind':'empty_reference','predicted_pairs':len(predicted),'correctly_empty':not predicted}
    tp = len(gold & predicted)
    denominator = len(gold)+len(predicted)
    crossing_gold = crossed_pairs(gold)
    crossing_predicted = crossed_pairs(predicted)
    return {
        'kind':'paired_reference','f1':2*tp/denominator,
        'crossing_pair_f1': 2*len(crossing_gold & crossing_predicted)/(len(crossing_gold)+len(crossing_predicted))
            if crossing_gold else None,
    }


def audit(path):
    counts = Counter()
    groups = {}
    with gzip.open(path,'rt') as stream:
        for line in stream:
            row = json.loads(line)
            valid,gold = reference(row)
            group = groups.setdefault(row['test_set'],Counter())
            group['rows'] += 1
            group['has_masked_positions'] += not valid.all()
            group['non_acgu'] += any(base not in 'ACGU' for base in row['sequence'])
            assert all(not valid[i] for i,base in enumerate(row['sequence']) if base not in 'ACGU')
            if not valid.any():
                group['unscorable'] += 1
                continue
            if gold:
                group['paired_reference'] += 1
                group['crossing_reference'] += bool(crossed_pairs(gold))
            else:
                group['empty_reference'] += 1
    for group in groups.values():
        counts.update(group)
        assert group['rows'] == sum(group[k] for k in ('unscorable','paired_reference','empty_reference'))
    result = {'status':'PASS','total':dict(counts),'test_sets':{k:dict(v) for k,v in groups.items()}}
    return result


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
