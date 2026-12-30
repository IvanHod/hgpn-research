"""OPENBLAS_NUM_THREADS=1 python -m src.place_split Z (or AA, base, prior)."""
import sys
from .place_energy import seeds,controls,variants,dynamic,run

split_modes = [(8,32,k) for k in ('splitplace','splitslot')]
grid = {'Z':split_modes,'AA':split_modes,'base':controls+variants[:2],
        'prior':variants[2:]+dynamic}

if __name__=='__main__':
    split = sys.argv[1]
    tag = 'place_split_'+split
    run.CASES[tag] = (99000 if split=='Z' else 100000,seeds)
    run.main(tag,grid[split])
