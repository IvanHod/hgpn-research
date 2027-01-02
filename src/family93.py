"""Cycle 93 uses the unchanged parallel family experiment."""
import sys
from pathlib import Path
from .family91 import Study, train
from .family91_visual import visual
from .family91_report import main as report

STUDY = Study(Path('results/family93'),(193011,193051),931)

if __name__=='__main__':
    if sys.argv[1]!='report':
        {'train':train,'visual':visual}[sys.argv[1]](map(int,sys.argv[2:]),STUDY)
    else:
        report(STUDY,93)
        path = STUDY.root/'README.md'
        links = ['## Вдоль и поперёк прямой · W4 без обучающих сдвигов','',
                 '[Парные разности](contrasts.json) · [Индексы](selected.json) · [Метод и выводы](report.md)','',
                 'Столбцы показывают, кто ошибся хотя бы в одном из двух поперечных переносов после подбора по RMS.','',
                 '| Seed | Никто | Только ring+ | Только Габор | Обе модели |','|---|---|---|---|---|']
        for seed in STUDY.starts:
            rows = [s for s in STUDY.read('selected.json') if s['seed']==seed]
            assert [(r['ring'],r['gabor']) for r in rows]==[(0,0),(1,0),(0,1),(1,1)]
            links.append(f'| {seed} | '+' | '.join(f"[№{r['index']}]({r['file']})" for r in rows)+' |')
        links.extend(['','## Все шесть семейств',''])
        path.write_text(path.read_text().replace('На листах W2','\n'.join(links)+'\nНа листах W2'))
