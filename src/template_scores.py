"""OPENBLAS_NUM_THREADS=1 python -m src.template_scores TAG."""
import sys
from .identity import controls,run

baseline = controls+[(8,32,'slot'),(8,32,'intrinsic')]
variants = [(8,32,'template'),(8,32,'descriptor')]
grid = {'template_base':baseline,'template':variants,'template_check':variants}

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES[tag] = (89000 if tag=='template' else 90000,(77,88,99))
    run.main(tag,grid[tag])
