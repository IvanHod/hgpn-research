"""OPENBLAS_NUM_THREADS=1 python -m src.diagonal diagonal [or diagonal_check]."""
import sys
from .contrast import run,cases

new = [(8,16,k+'_set') for k in ('xd','yd','diag','xyd')]

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(diagonal=(83000,(77,88,99)),diagonal_check=(84000,(77,88,99)))
    run.main(tag,cases+new if tag=='diagonal_check' else new)
