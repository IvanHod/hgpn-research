"""OPENBLAS_NUM_THREADS=1 python -m src.role_cross V (or W)."""
import sys
from . import interact_run as run
from .window_roles import fresh

early = (77,88,99)
original = [(8,32,k) for k in ('fixedrole','learnrole','outputgain','dualchange',
                               'mean','set','ordered')]+[(8,0,'single'),(16,0,'single')]
common = [(8,32,k) for k in ('fixedmap','learnmap')]

if __name__=='__main__':
    split = sys.argv[1]
    base,seeds = {'V':(95000,fresh),'W':(96000,early)}[split]
    for prefix,starts,grid in [('roles_cross_',seeds,original),('roles_map_',early+fresh,common)]:
        tag = prefix+split
        run.CASES[tag] = (base,starts)
        run.main(tag,grid)
