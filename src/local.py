"""OPENBLAS_NUM_THREADS=1 python -m src.local"""
from .envelopes import run

MODES = ('free','free_local','ring_center','ring_center_local')

if __name__ == '__main__':
    run('local',(26001,26002,26003),(11,22,33,44,55,66),MODES)
    run('local_check',(27001,27002,27003),(77,88,99,111,122,133),MODES)
