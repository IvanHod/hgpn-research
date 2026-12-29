"""OPENBLAS_NUM_THREADS=1 python -m src.paired_heads paired_heads [or paired_heads_check]."""
import sys
from .coordinate import run,controls
from .interactions import PAIRS

variants = [(8,16,k) for k in PAIRS]
cases = controls+[(8,16,'phasehead'),(8,16,'fullcoord')]+variants

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(paired_heads=(86000,(77,88,99)),paired_heads_check=(87000,(77,88,99)))
    run.main(tag,cases if tag=='paired_heads_check' else variants)
