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
        path = STUDY.root/'README.md'
        links = ['## Направление переноса · W4', '',
                 '[Анализ на общих фигурах](common.json) · [Индексы](directions.json)', '',
                 '| Seed | Прямая, оси совпали | Прямая, разошлись | Дуга, совпали | Дуга, разошлись |',
                 '|---|---|---|---|---|']
        for seed in STUDY.starts:
            rows = [s for s in STUDY.read('directions.json') if s['seed']==seed]
            assert [(s['truth'],s['agree']) for s in rows]==[(0,True),(0,False),(2,True),(2,False)]
            links.append(f'| {seed} | '+' | '.join(f"[№{s['index']}]({s['file']})" for s in rows)+' |')
        links.extend(['','Сопоставлены ось Габора и ось максимального изменения растра. Ниже все шесть семейств.', ''])
        path.write_text(path.read_text().replace('На листах W2','\n'.join(links)+'\nНа листах W2'))
    else:
        {'train':train,'visual':visual}[sys.argv[1]](map(int,sys.argv[2:]),STUDY)
