"""OPENBLAS_NUM_THREADS=1 python -m src.widths wide [or wide_check]."""
import sys
from . import interact_run as run


def grid(check):
    widths = (4,6,8,12,16) if check else (6,12,16)
    # For the exploratory panel reuse the matching cycle 34 controls.
    cases = [(w,0,'single') for w in widths]
    for w,o in ((8,8),(8,16),(12,16)):
        modes = ('slot',) if o==8 and not check else ('mean','slot','set','ordered')
        cases.extend((w,o,k) for k in modes)
    return cases


if __name__ == '__main__':
    tag = sys.argv[1]
    run.CASES.update(wide=run.CASES['direct'],wide_check=(76000,(77,88,99)))
    run.main(tag,grid(tag=='wide_check'))
