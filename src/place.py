"""OPENBLAS_NUM_THREADS=1 python -m src.place X (or Y, base)."""
import sys
from .width64 import seeds,controls,run

variants = [(8,32,k) for k in ('place','place_xy','slotgroup')]
grid = {'X':variants,'Y':variants,'base':controls}

if __name__=='__main__':
    split = sys.argv[1]
    tag = 'place_'+split
    run.CASES[tag] = (97000 if split=='X' else 98000,seeds)
    run.main(tag,grid[split])
