"""OPENBLAS_NUM_THREADS=1 python -m src.concentration focus [or focus_check]."""
import sys
from . import interact_run as run

controls = [(8,0,'single'),(16,0,'single')]+[(8,16,k) for k in ('mean','slot','set','ordered')]
variants = [(8,16,'unit_set'),(8,16,'unit_ordered')]

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(focus=(76000,(77,88,99)),focus_check=(77000,(77,88,99)))
    run.main(tag,(controls if tag=='focus_check' else [])+variants)
