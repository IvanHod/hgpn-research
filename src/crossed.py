"""Cycle 4. OPENBLAS_NUM_THREADS=1 python -m src.crossed"""
from .orders import run


def crossed():
    variants = [('free', cut, False) for cut in (False, True)]
    for label, splits in [('a', (1001, 2002)), ('b', (9010, 9011))]:
        for shuffle in (None, 17001):
            tag = 'cross_' + label + ('' if shuffle is None else '_common')
            run(tag, 10010, variants, splits, (11, 22, 33, 44, 55, 66),
                shuffle_seed=shuffle)


def centers():
    variants = [('soft', False, c) for c in (False, True, 'half_pi', 'pi')]
    run('center_angles', 11011, variants, (11012, 11013), (77, 88, 99, 111, 122, 133),
        shuffle_seed=17002)


if __name__ == '__main__':
    crossed()
    centers()
