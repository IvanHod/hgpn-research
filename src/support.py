"""OPENBLAS_NUM_THREADS=1 python -m src.support support [or support_check]."""
import sys
from .concentration import run,controls

parts = [(8,16,'within_set'),(8,16,'between_set')]
cases = controls+[(8,16,'spread_set')]+parts

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(support=(80000,(77,88,99)),support_check=(81000,(77,88,99)))
    run.main(tag,cases if tag=='support_check' else parts)
