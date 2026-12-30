"""OPENBLAS_NUM_THREADS=1 python -m src.place_sign AA (or AB, base, prior)."""
import sys
from .place_split import seeds,controls,variants,dynamic,split_modes,run

signed = [(8,32,k) for k in ('signplace','absplace','signslot','absslot')]
grid = {'AA':signed,'AB':signed,'base':controls+variants,'prior':dynamic+split_modes}

if __name__=='__main__':
    split = sys.argv[1]
    tag = 'place_sign_'+split
    run.CASES[tag] = (100000 if split=='AA' else 101000,seeds)
    run.main(tag,grid[split])
