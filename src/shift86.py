"""Replication with fresh panels and fixed training protocol."""
from concurrent.futures import ProcessPoolExecutor
from .shift85 import train, load, save
from .shift85_fields import run


def fresh(i):
    train(i, (186011,186051), 861, 'shift86')


def panel(i):
    return load(i,'shift86')


def fields(row):
    return run(row,'shift86')


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(fresh,range(2)))
        save('shift86_fields.json',dict(rows=list(pool.map(fields,panel(0)[0]+panel(1)[0]))))
