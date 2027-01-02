"""Run the cycle 87 protocol on new data without modifying prior outputs."""
import sys
from pathlib import Path
from . import night87,night87_audit,night87_gallery,night87_report

STUDY = night87.Study(Path('results/night89'),(189011,189051),891)


if __name__=='__main__':
    for step in sys.argv[1:]:
        if step in ('parallel','sequential','controls'):
            night87.main(step,STUDY)
        else:
            {'audit':night87_audit,'gallery':night87_gallery,
             'report':night87_report}[step].main(STUDY)
