"""OPENBLAS_NUM_THREADS=1 python -m src.channel_run"""
from .hierarchy_run import run

VARIANTS = ((2,False),(2,True))

if __name__=='__main__':
    run('channels',(41001,41002,41003),(11,22,33),VARIANTS)
    run('channels_check',(42001,42002,42003),(44,55,66),VARIANTS)
