"""OPENBLAS_NUM_THREADS=1 python -m src.place_energy_report Y (or Z)."""
import sys
from .place_energy import controls,variants,dynamic
from .width64_report import compare


def report(split):
    source = {'Y':['place_base','place_Y'],'Z':'place_energy_base'}[split]
    names = [k+str(o or w) for w,o,k in controls+variants+dynamic]
    compare('place_energy_'+split,source,dynamic,{k+str(o):names for w,o,k in dynamic},
            controls=controls+variants)


if __name__=='__main__':
    report(sys.argv[1])
