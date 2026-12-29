"""OPENBLAS_NUM_THREADS=1 python -m src.expand_outputs expand [or expand_check]."""
import sys
from . import interact_run as run

rules = ('phasehead','phasefreq','mean','set','ordered')
new = [(8,32,k) for k in rules]
controls = [(8,0,'single'),(16,0,'single')]+[(8,16,k) for k in rules]

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(expand=(87000,(77,88,99)),expand_check=(88000,(77,88,99)))
    run.main(tag,controls+new if tag=='expand_check' else new)
