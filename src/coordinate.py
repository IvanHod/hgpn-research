"""OPENBLAS_NUM_THREADS=1 python -m src.coordinate coord [or coord_check]."""
import sys
from .concentration import run,controls

variants = [(8,16,k) for k in ('localcoord','fullcoord','diagstart')]
cases = controls+[(8,16,'xyd_set')]+variants

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(coord=(84000,(77,88,99)),coord_check=(85000,(77,88,99)))
    run.main(tag,cases if tag=='coord_check' else variants)
