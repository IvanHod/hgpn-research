"""OPENBLAS_NUM_THREADS=1 python -m src.window_mass TAG."""
import sys
from .expand_inputs import controls,variants,run

baseline = controls+variants
local = [(w,32,'windowmass') for w in (8,16)]
grid = {'window_mass':local,'window_mass_base':baseline,'window_mass_check':local}

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES[tag] = (93000 if tag=='window_mass' else 94000,(77,88,99))
    run.main(tag,grid[tag])
