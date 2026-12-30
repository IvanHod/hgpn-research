"""OPENBLAS_NUM_THREADS=1 python -m src.window_gain TAG."""
import sys
from .window_mass import baseline,local,run

controls = baseline+local
variants = [(w,32,k) for w in (8,16) for k in ('sharedgain','outputgain')]
grid = {'window_gain':variants,'window_gain_base':controls,'window_gain_check':variants}

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES[tag] = (94000 if tag=='window_gain' else 95000,(77,88,99))
    run.main(tag,grid[tag])
