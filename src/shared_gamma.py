"""OPENBLAS_NUM_THREADS=1 python -m src.shared_gamma shared [or shared_check]."""
import sys
from .magnitude import grid,run

shared = [(8,16,'shared_set'),(8,16,'shared_ordered')]

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(shared=(78000,(77,88,99)),shared_check=(79000,(77,88,99)))
    run.main(tag,grid+shared if tag=='shared_check' else shared)
