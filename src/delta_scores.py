"""OPENBLAS_NUM_THREADS=1 python -m src.delta_scores TAG."""
import sys
from .template_scores import baseline,run

controls = baseline+[(8,32,'template')]
new = [(8,32,'delta')]
grid = {'delta_base':controls,'delta':new,'delta_check':new}

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES[tag] = (90000 if tag=='delta' else 91000,(77,88,99))
    run.main(tag,grid[tag])
