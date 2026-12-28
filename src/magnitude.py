"""OPENBLAS_NUM_THREADS=1 python -m src.magnitude mag [or mag_check]."""
import sys
from .concentration import run,controls,variants

extended = [(8,16,'mag_set'),(8,16,'mag_ordered')]
grid = controls+variants+extended

if __name__=='__main__':
    tag = sys.argv[1]
    run.CASES.update(mag=(77000,(77,88,99)),mag_check=(78000,(77,88,99)))
    run.main(tag,grid if tag=='mag_check' else extended)
