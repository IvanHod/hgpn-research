"""OPENBLAS_NUM_THREADS=1 python -m src.joint joint [or joint_check]."""
import sys
from .support import run,cases

new = [(8,16,k+'_set') for k in ('tied','dual','pooled')]

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(joint=(81000,(77,88,99)),joint_check=(82000,(77,88,99)))
    run.main(tag,cases+new if tag=='joint_check' else new)
