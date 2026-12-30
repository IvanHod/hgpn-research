"""OPENBLAS_NUM_THREADS=1 python -m src.place_report X (or Y)."""
import sys
from .place import controls,variants
from .width64_report import compare


def report(split):
    source = {'X':'width64_base','Y':'place_base'}[split]
    names = [k+str(o or w) for w,o,k in controls+variants]
    compare('place_'+split,source,variants,{k+str(o):names for w,o,k in variants})


if __name__=='__main__':
    report(sys.argv[1])
