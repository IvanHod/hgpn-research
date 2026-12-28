"""OPENBLAS_NUM_THREADS=1 python -m src.spread spread [or spread_check]."""
import sys
from .concentration import run,controls

variants = [(8,16,'spread_set'),(8,16,'spread_ordered')]

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(spread=(79000,(77,88,99)),spread_check=(80000,(77,88,99)))
    run.main(tag,controls+variants if tag=='spread_check' else variants)
