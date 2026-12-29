"""OPENBLAS_NUM_THREADS=1 python -m src.expand_inputs TAG."""
import sys
from . import interact_run as run

rules = ('dualchange','set','mean','ordered')
controls = [(8,0,'single'),(16,0,'single')]+[(8,32,k) for k in rules]
variants = [(16,32,k) for k in rules]
grid = {'expand_inputs':variants,'expand_inputs_base':controls,'expand_inputs_check':variants}

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES[tag] = (92000 if tag=='expand_inputs' else 93000,(77,88,99))
    run.main(tag,grid[tag])
