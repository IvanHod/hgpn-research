"""OPENBLAS_NUM_THREADS=1 python -m src.specialize heads [or heads_check]."""
import sys
from .coordinate import run,controls
from .interactions import SPECIAL

variants = [(8,16,k) for k in SPECIAL]
cases = controls+[(8,16,'localcoord'),(8,16,'fullcoord')]+variants

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(heads=(85000,(77,88,99)),heads_check=(86000,(77,88,99)))
    run.main(tag,cases if tag=='heads_check' else variants)
