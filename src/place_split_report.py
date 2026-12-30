"""OPENBLAS_NUM_THREADS=1 python -m src.place_split_report Z (or AA)."""
import sys
from .place_split import controls,variants,dynamic,split_modes
from .width64_report import compare


def report(split):
    source = {'Z':['place_energy_base','place_energy_Z'],
              'AA':['place_split_base','place_split_prior']}[split]
    prior = controls+variants+dynamic
    names = [k+str(o or w) for w,o,k in prior+split_modes]
    compare('place_split_'+split,source,split_modes,
            {k+str(o):names for w,o,k in split_modes},controls=prior)


if __name__=='__main__':
    report(sys.argv[1])
