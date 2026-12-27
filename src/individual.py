"""OPENBLAS_NUM_THREADS=1 python -m src.individual"""
from .hierarchy_run import run
from .channel_audit import audit


def experiment(tag,base,seeds):
    run(tag,(base+1,base+2,base+3),seeds,((2,False),(2,'individual')))
    audit(tag,base+4)


if __name__=='__main__':
    experiment('individual',43000,(11,22,33))
    experiment('individual_check',44000,(44,55,66))
