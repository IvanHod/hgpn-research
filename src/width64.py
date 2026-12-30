"""OPENBLAS_NUM_THREADS=1 python -m src.width64 W (or X, base)."""
import sys
from . import interact_run as run

seeds = (77,88,99)
rules = ('dualchange','outputgain','mean','set','ordered')
controls = [(8,0,'single'),(16,0,'single')]+[(8,32,k) for k in rules]
wide = [(8,64,k) for k in rules]
grid = {'W':wide,'X':wide,'base':controls}

if __name__=='__main__':
    split = sys.argv[1]
    tag = 'width64_'+split
    run.CASES[tag] = (96000 if split=='W' else 97000,seeds)
    run.main(tag,grid[split])
