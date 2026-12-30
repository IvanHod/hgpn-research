"""OPENBLAS_NUM_THREADS=1 python -m src.place_sign_report AA (or AB)."""
import sys
from .place_sign import controls,variants,dynamic,split_modes,signed
from .width64_report import compare


def report(split):
    source = {'AA':['place_split_base','place_split_prior','place_split_AA'],
              'AB':['place_sign_base','place_sign_prior']}[split]
    prior = controls+variants+dynamic+split_modes
    names = [k+str(o or w) for w,o,k in prior+signed]
    compare('place_sign_'+split,source,signed,
            {k+str(o):names for w,o,k in signed},controls=prior)


if __name__=='__main__':
    report(sys.argv[1])
