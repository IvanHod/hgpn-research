"""Extend standard night-series index with pair galleries and seed-level statistics."""
from .night88 import STUDY
from .night87_report import main as index,stats


def main():
    index(STUDY)
    path = STUDY.root/'README.md'
    doc = path.read_text()
    items = STUDY.read('pairs_gallery.json')
    links = ['## Парные листы · угол и дуга',
             'Числа под полями показывают вклад H в разность баллов пары. Слева W2, справа W4. [Протокол и выводы](report.md) · [Цифры](pairs_summary.json) · [Прогнозы](pairs_gallery.json)',
             '', '| Seed | W4 верна на обеих | W2 верна на обеих | Порядок верен, есть ошибка W4 | Смена порядка W4 |',
             '|---|---|---|---|---|']
    for seed in STUDY.starts:
        examples = [r for r in items if r['seed']==seed]
        assert len(examples)==4
        for r in examples:
            assert (STUDY.root/r['file']).is_file()
        links.append(f'| {seed} | '+' | '.join(f"[№{r['index']}]({r['file']})" for r in examples)+' |')
    links.extend(['','[Цикл 87](../night87/README.md) · [Параллельный режим](pairs_parallel.json) · [Остаточный режим](pairs_sequential.json) · [Контроли](pairs_controls.json)',''])
    summary = {}
    for mode in ('parallel','sequential','controls'):
        rows = STUDY.read('pairs_'+mode+'.json')
        for name,w,aug in sorted(set((r['mode'],r['w'],r['aug']) for r in rows)):
            group = [r for r in rows if (r['mode'],r['w'],r['aug'])==(name,w,aug)]
            assert len(group)==6
            result = {}
            for key in ('original','shift','matched'):
                metrics = ('rank','binary','arc_preference','both')
                result[key] = {k:stats([sum(p[key][k] for p in r['panels'])/2 for r in group])
                               for k in metrics}
                if key!='original':
                    result[key]['before_rank'] = stats([sum(p[key]['before']['rank'] for p in r['panels'])/2
                                                        for r in group])
            summary[f'{name}{w}_{aug}'] = result
    STUDY.write('pairs_summary.json',summary)
    path.write_text(doc.replace('**Как читать лист.', '\n'.join(links)+'\n**Как читать лист.'))


if __name__=='__main__':
    main()
