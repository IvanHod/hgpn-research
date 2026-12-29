"""OPENBLAS_NUM_THREADS=1 python -m src.identity TAG."""
import sys
from . import interact_run as run

controls = [(8,0,'single'),(16,0,'single')]+[(8,32,k) for k in ('mean','set','ordered')]
grid = {'identity_slot':[(8,32,'slot')], 'identity_base':controls+[(8,32,'slot')],
        'identity':[(8,32,'intrinsic')], 'identity_check':[(8,32,'intrinsic')]}

if __name__=='__main__':
    tag = sys.argv[1]
    base = 88000 if tag in ('identity_slot','identity') else 89000
    run.CASES[tag] = (base,(77,88,99))
    run.main(tag,grid[tag])
