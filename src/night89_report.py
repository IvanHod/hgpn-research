"""Rebuild the night index and aggregate independent diagnostics per model first."""
import re
import numpy as np
from .night89 import STUDY
from .night87_report import main as standard,stats


def main():
    standard(STUDY)
    links = ['## Вклад каждой H в отрыв от соперника',
             '[Сводка серии 87–89](report.md) · [Энергия по запускам](energy.json) · [Средние и SD](energy_summary.json) · [Прогнозы пар](energy_gallery.json)',
             '', '| Seed | Побеждает прямая | Побеждает крест | Потеря после сдвига | Эффект равных норм |',
             '|---|---|---|---|---|']
    for seed in STUDY.starts:
        rows = [a for a in STUDY.read('energy_gallery.json') if a['seed']==seed]
        assert len(rows)==4
        links.append(f'| {seed} | '+' | '.join(f"[№{a['index']}]({a['file']})" for a in rows)+' |')
    links += ['', 'Отбор по W4 описан в отчёте. Ниже 32 листа основного теста.', '']
    p = STUDY.root/'README.md'
    doc = p.read_text().replace('**Как читать лист.', '\n'.join(links)+'\n**Как читать лист.')
    models = {}
    for r in STUDY.read('energy.json'):
        models.setdefault(f"{r['mode']}{r['w']}_{r['aug']}",[]).append(r['panels'])
    summary = {}
    for key,rows in models.items():
        assert len(rows)==6
        summary[key] = {v:{k:{m:stats([np.mean([p[v][k][m] for p in pair]) for pair in rows])
            for m in ('rank','binary','both','blocked','line_only','cross_only','mixed')}
            for k in ('original','before','shifted')} for v in ('raw','common','equal')}
    STUDY.write('energy_summary.json',summary)
    for link in re.findall(r'\]\(([^)]+)\)',doc+(STUDY.root/'report.md').read_text()):
        assert (STUDY.root/link).is_file(),link
    p.write_text(doc)


if __name__=='__main__':
    main()
