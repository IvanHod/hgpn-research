"""Cycle 93 uses the unchanged parallel family experiment."""
import sys
from pathlib import Path
from .family91 import Study, train
from .family91_visual import visual
from .family91_report import main as report

STUDY = Study(Path('results/family93'),(193011,193051),931)

if __name__=='__main__':
    if sys.argv[1]=='report':
        report(STUDY,93)
    else:
        {'train':train,'visual':visual}[sys.argv[1]](map(int,sys.argv[2:]),STUDY)
