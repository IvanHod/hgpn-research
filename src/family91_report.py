"""Generate the linked index and machine-readable aggregate statistics."""
import re
import numpy as np
from .family91_visual import STUDY, NAMES
from .night87_report import stats


def main(study=STUDY,cycle=91):
    lines = [f'# Цикл {cycle} · шесть семейств на окне 5×5','',
             '[Выводы](report.md) · [Формулы и бюджет](math.md) · [Сводка](summary.json)','',
             'На листах W2 слева и W4 справа. Верхние две строки показывают базу. Ниже для каждого входа показаны адаптированные поля при инициализации, после обучения и после сдвига вправо на 0,5 px. Красный +1, белый 0, синий −1. Сетка 72×72 служит только для показа.','']
    summary = {}
    for aug in (0,1):
        rows,models,pairs = [],[],[]
        lines.extend(['## '+['Без обучающих сдвигов','С обучающими сдвигами'][aug],''])
        for i,seed in enumerate(study.starts):
            file = f'runs_{i}_{aug}.json'
            audit = f'audit_{i}_{aug}.json'
            rows.extend(study.read(file))
            data = study.read(audit)
            models.extend(data['models'])
            pairs.extend(data['matching'])
            lines.extend([f'### Seed {seed} · [Веса и ошибки]({file}) · [Поля и абляции]({audit}) · [Примеры](examples_{i}.json)','',
                          '| Семейство | Прямая | Угол | Дуга | Крест |','|---|---|---|---|---|'])
            for k,name in NAMES.items():
                files = [s['file'] for s in study.read(f'examples_{i}.json') if s['mode']==k and s['aug']==aug]
                assert len(files)==4
                lines.append('| '+name+' | '+' | '.join(f'[{c}]({f})' for c,f in zip(['Прямая','Угол','Дуга','Крест'],files))+' |')
            lines.append('')
        lines.extend(['### Средние по шести запускам','',
                      'Accuracy в % ± SD. Слева весь исходный тест, справа перенос 0,5 px без обрезки. Macro и смена в % для переноса.','',
                      '| Банк | Исходные | Перенос | Macro | Смена | CE |','|---|---:|---:|---:|---:|---:|'])
        for k,name in NAMES.items():
            for w in (2,4):
                def group(items):
                    return [r for r in items if r['mode']==k and r['w']==w]
                g = group(rows)
                assert len(g)==6
                doc = {m:{a:stats([r['scores'][m][a] for r in g]) for a in ('acc','macro','flip','ce','lost','gained')}
                       for m in g[0]['scores']}
                slots = [s for r in group(models) for s in r['slots']]
                doc['fields'] = {a:np.mean([s[a] for s in slots]) for a in slots[0] if a not in ('H','class_drop')}
                doc['matches'] = {a:np.mean([r[a] for r in group(pairs)]) for a in ('index','optimal')}
                doc['cpu'] = sum(r['cpu'] for r in g)
                summary[f'{k}{w}_{aug}'] = doc
                def acc(key):
                    a,b = doc[key]['acc'][:2]
                    return f'{100*a:.2f} ± {100*b:.2f}'
                m = doc['inside0.5']
                lines.append(f"| {name} W{w} | {acc('all0')} | {acc('inside0.5')} | {100*m['macro'][0]:.2f} | {100*m['flip'][0]:.2f} | {m['ce'][0]:.3f} |")
        lines.append('')
    study.write('summary.json',summary)
    text = '\n'.join(lines)
    for path in re.findall(r'\]\(([^)]+)\)',text+(study.root/'report.md').read_text()):
        assert (study.root/path).is_file(),path
    (study.root/'README.md').write_text(text)


if __name__=='__main__':
    main()
