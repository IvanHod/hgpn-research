"""OPENBLAS_NUM_THREADS=1 python -m src.contrast contrast [or contrast_check]."""
import sys
from .concentration import run,controls

variants = [(8,16,'signed_set'),(8,16,'unsigned_set')]
cases = controls+[(8,16,'dual_set'),(8,16,'pooled_set')]+variants

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(contrast=(82000,(77,88,99)),contrast_check=(83000,(77,88,99)))
    run.main(tag,cases if tag=='contrast_check' else variants)
