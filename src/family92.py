"""Replicate the family panel and evaluate axis sensitivity on fixed models."""
from pathlib import Path
import sys
from .family91 import train, Study
from .family91_visual import visual
from .family91_report import main as report

STUDY = Study(Path('results/family92'),(192011,192051),921)

if __name__=='__main__':
    if sys.argv[1]=='report':
        report(STUDY,92)
    else:
        {'train':train,'visual':visual}[sys.argv[1]](map(int,sys.argv[2:]),STUDY)
