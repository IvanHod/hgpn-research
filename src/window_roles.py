"""OPENBLAS_NUM_THREADS=1 python -m src.window_roles TAG."""
import sys
from . import interact_run as run

controls = [(8,0,'single'),(16,0,'single')]+[(8,32,k) for k in
            ('mean','set','ordered','dualchange','windowmass','sharedgain','outputgain')]
variants = [(8,32,k) for k in ('halfrole','fixedrole','learnrole')]
grid = {'roles':variants,'roles_base':controls,'roles_check':variants}
fresh = (111,122,133)

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES[tag] = (95000,(77,88,99)) if tag=='roles' else (96000,fresh)
    run.main(tag,grid[tag])
