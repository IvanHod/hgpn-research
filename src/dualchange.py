"""OPENBLAS_NUM_THREADS=1 python -m src.dualchange TAG."""
import sys
from .delta_scores import controls,new,run

baseline = controls+new
variants = [(8,32,'dualchange'),(8,32,'dualstate')]
grid = {'dualchange_base':baseline,'dualchange':variants,'dualchange_check':variants}

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES[tag] = (91000 if tag=='dualchange' else 92000,(77,88,99))
    run.main(tag,grid[tag])
