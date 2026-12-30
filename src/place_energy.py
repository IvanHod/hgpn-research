"""OPENBLAS_NUM_THREADS=1 python -m src.place_energy Y (or Z, base)."""
import sys
from .place import seeds,controls,variants,run

dynamic = [(8,32,k) for k in ('energyplace','energyslot')]
grid = {'Y':dynamic,'Z':dynamic,'base':controls+variants}

if __name__=='__main__':
    split = sys.argv[1]
    tag = 'place_energy_'+split
    run.CASES[tag] = (98000 if split=='Y' else 99000,seeds)
    run.main(tag,grid[split])
