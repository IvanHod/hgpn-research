"""Validate sheets, tabulate paired results and link each class."""
import csv
import re
from PIL import Image
import numpy as np
from .night87 import DEFAULT
from .night87_gallery import SLUGS,CLASSES


def stats(x):
    v = np.asarray(x)
    return [v.mean(),v.std(ddof=1),v[:3].mean(),v[3:].mean()]


def main(study=DEFAULT):
    read,write = study.read,study.write
    lines = ['''# Ночная серия · 02.01.2027 · W2 и W4

[Краткий отчёт](report.md) · [Все показатели по гармоникам](slots.csv) · [Вариативность и парные ошибки](audit.json) · [Сводка](summary.json) · [Индексы и прогнозы](examples.json)

**Как читать лист.** Слева W2, справа W4. Сверху базовые поля до применения входа. В каждой тройке ниже — адаптация начальных весов, адаптация обученных весов и тех же обученных весов после сдвига вправо на 0,5 px. Указаны класс, индекс тестовой фигуры с нуля, вывод Linear и правильность. Вход 5×5, аналитические поля на сетке 72×72, единая шкала от −1 до +1. Порядок фиксирован в пределах банка.

Первый допустимый пример без обрезки и ещё три из того же класса. Последовательно выбираем фигуру, которая добавляет больше всего ещё не показанных сочетаний модели и правильности ответа на исходном входе. При равенстве берём меньший индекс. Эти примеры иллюстративны. Цифры в отчёте рассчитаны независимо от отбора.

| Seed | Адаптация | Обучающие сдвиги | Прямая | Угол | Дуга | Крест |
|---|---|---|---|---|---|---|''']
    examples = read('examples.json')
    assert len(examples)==32
    for r in examples:
        with Image.open(study.root/r['file']) as im:
            assert im.size==(1440,1920)
            im.verify()
        assert len(set(r['ids']))==4
    for seed in study.starts:
        for mode,label in [('parallel','Параллельно'),('sequential','По остатку')]:
            for aug in (0,1):
                links = [f'[{name}]({seed}_{mode}_{aug}_{slug}.png)' for name,slug in zip(CLASSES,SLUGS)]
                lines.append(f"| {seed} | {label} | {['нет','да'][aug]} | "+' | '.join(links)+' |')
    lines.extend(['','## Полный тест и сдвиг на 0,5 px без обрезки','',
        'Среднее ± выборочное SD шести запусков в процентах. Веса и матрицы ошибок открываются по названию модели. Смена — доля пар с разными ответами.','',
        '| Модель | Сдвиги при обучении | Параметры | MAC | Исходная accuracy | Accuracy сдвига | Macro recall сдвига | Смена |',
        '|---|---|---|---|---|---|---|---|'])
    summary = {}
    for mode in ('parallel','sequential','controls'):
        for aug in (0,1):
            file = f'{mode}_{aug}.json'
            rows = read(file)
            for w in sorted(set(a['w'] for a in rows)):
                b = [a for a in rows if a['w']==w]
                key = f"{b[0]['mode']}{w}"
                doc = dict(cpu=sum(r['cpu'] for r in b))
                for name in b[0]['scores']:
                    a = [r['scores'][name] for r in b]
                    doc[name] = {k:stats([r[k] for r in a]) for k in ('acc','flip','macro','ce')}
                    doc[name]['drop'] = stats([r['lost']-r['gained'] for r in a])
                    cm = np.sum([r['cm'] for r in a],0)
                    doc[name]['recall'] = (cm.diagonal()/cm.sum(1)).tolist()
                summary[f'{key}_{aug}'] = doc
                def display(a):
                    return f'{a[0]*100:.2f} ± {a[1]*100:.2f}'
                m = doc['inside0.5']
                lines.append(f"| [{key}]({file}) | {['нет','да'][aug]} | {b[0]['params']} | {b[0]['mac']} | "
                    f"{display(doc['all0']['acc'])} | {display(m['acc'])} | {100*m['macro'][0]:.2f} | {100*m['flip'][0]:.2f} |")
    write('summary.json',summary)
    with (study.root/'slots.csv').open('w',newline='') as f:
        rows = []
        for r in read('audit.json')['models']:
            for slot in r['slots']:
                drop = slot.pop('class_drop')
                rows.append({**{k:r[k] for k in ('mode','seed','aug','w')},**slot,**dict(zip(SLUGS,drop))})
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    doc = '\n'.join(lines)+'\n'
    for link in re.findall(r'\]\(([^)]+)\)',doc):
        assert (study.root/link).exists(),link
    (study.root/'README.md').write_text(doc)


if __name__=='__main__':
    main()
