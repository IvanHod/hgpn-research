"""Rebuild the night index and aggregate independent diagnostics per model first."""
import re
import numpy as np
from .night90 import STUDY
from .night87_report import main as standard,stats


def main():
    standard(STUDY)
    links = ['## Смена ведущей H и прогноза W4',
             '[Сводка серии 87–90](report.md) · [Вклады по запускам](leader.json) · [Средние и SD](leader_summary.json) · [Прогнозы пар](leader_gallery.json)',
             '', '| Seed | Без смен | Только прогноз | Только лидер | Обе смены |',
             '|---|---|---|---|---|']
    for seed in STUDY.starts:
        rows = [a for a in STUDY.read('leader_gallery.json') if a['seed']==seed]
        assert len(rows)==4
        links.append(f'| {seed} | '+' | '.join(f"[№{a['index']}]({a['file']})" for a in rows)+' |')
    links += ['', 'Отбор по W4 описан в отчёте. Ниже 32 листа основного теста.', '']
    p = STUDY.root/'README.md'
    doc = p.read_text().replace('**Как читать лист.', '\n'.join(links)+'\n**Как читать лист.')
    models = {}
    for r in STUDY.read('leader.json')["rows"]:
        models.setdefault(f"{r['mode']}{r['w']}_{r['aug']}",[]).append(r['panels'])
    summary = {}
    for key,rows in models.items():
        assert len(rows)==6
        summary[key] = {}
        for v in ('raw','local','fixed'):
            metrics = summary[key][v] = {}
            for k in ('rank','binary','both','blocked'):
                metrics[k] = [stats([np.mean([p[v][k][i] for p in pair]) for pair in rows])
                          for i in (0,1)]
            for k in ('switch','n_mixed','within','flip_switch','flip_stable','flip',
                      'repair_leader','repair_random','harm','harm_random','both_restore','both_random'):
                if all(p[v].get(k) is not None for pair in rows for p in pair):
                    metrics[k] = stats([np.mean([p[v][k] for p in pair]) for pair in rows])
    STUDY.write('leader_summary.json',summary)
    for link in re.findall(r'\]\(([^)]+)\)',doc+(STUDY.root/'report.md').read_text()):
        assert (STUDY.root/link).is_file(),link
    p.write_text(doc)


if __name__=='__main__':
    main()
