"""Paired W2/W4 maps and exact margins against the strongest competing label."""
import numpy as np
from PIL import Image,ImageDraw
from matplotlib import colormaps
from .night87_gallery import font,CLASSES,INK,GRAY
from .night87_audit import evaluate
from .night87 import grid
from .night89_energy import STUDY,TESTS,pairs,variants,classify,logits


def margins(row,x):
    layer,p,z,q,f = evaluate(row,x)
    w = row['w']
    target = np.broadcast_to([1,2],z.shape[:2])
    other = np.where(np.eye(4)[target],-np.inf,z).argmax(-1)
    weight = p[2].T[target]-p[2].T[other]
    terms = (f*weight).reshape(*target.shape,w,6).sum(-1)
    bias = p[3][target]-p[3][other]
    margin = (z*(np.eye(4)[target]-np.eye(4)[other])).sum(-1)
    np.testing.assert_allclose(terms.sum(-1)+bias,margin,atol=1e-12)
    return grid(layer,n=72).fields(q)[0],dict(pred=z.argmax(-1).tolist(),rival=other.tolist(),
           margin=margin.tolist(),bias=bias.tolist(),terms=terms.tolist())


def sheet(models,test,i,x):
    seed = models[0]['seed']
    name = f'energy_{seed}_{i}.png'
    record = dict(file=name,seed=seed,test=test,index=i)
    img = Image.new('RGB',(1570,1590),'#eef3f6')
    draw = ImageDraw.Draw(img)
    def label(x,y,s,n=20,bold=False,color=INK,anchor='lm'):
        draw.text((x,y),s,font=font(n,bold),fill=color,anchor=anchor)
    draw.rectangle((0,0,1570,102),fill=INK)
    label(30,34,f'Конкуренция классов    /    пара №{i}     •     seed {seed}     •     тест {test}',30,True,'white')
    label(30,77,'Параллельная адаптация без обучающих сдвигов   /   Вклад H в отрыв верного класса от сильнейшего соперника',21,False,'white')
    for k,title in enumerate(('Общее ослабление','Равная энергия','Равные нормы  •  +0,5 px')):
        top = 114+k*448
        draw.rounded_rectangle((16,top,1554,top+435),12,fill='white')
        label(34,top+25,title,21,True)
        for c in range(2):
            y = top+64+190*c
            label(34,y+37,CLASSES[c+1],21,True)
            label(34,y+76,f'‖x‖ {np.linalg.norm(x[k,c]):.2f}',18,False,GRAY)
            tile = Image.fromarray(np.uint8(255*x[k,c].reshape(5,5)))
            img.paste(tile.resize((110,110),Image.Resampling.NEAREST),(151,y))
    for row,left in zip(models,(283,783)):
        h,m = margins(row,x)
        w = row['w']
        record[str(w)] = m
        for k in range(3):
            top = 114+k*448
            label(left+129,top+26,f'W{w}',22,True)
            for c in range(2):
                y = top+64+190*c
                p = m['pred'][k][c]
                label(left,y+12,CLASSES[p],22,True,'#007463' if p==c+1 else '#b63526')
                label(left,y+49,'vs '+CLASSES[m['rival'][k][c]],18,False,GRAY)
                label(left,y+94,f"Отрыв {m['margin'][k][c]:+.4f}",16,True)
                label(left,y+148,f"База b {m['bias'][k][c]:+.2f}",17,False,GRAY)
                for j in range(w):
                    l = left+185+144*j
                    label(l+64,top+27,f'H{j+1}',21,True,GRAY,'mm')
                    a = colormaps['RdBu_r']((h[k,c,j].reshape(72,72)+1)/2,bytes=True)[...,:3]
                    img.paste(Image.fromarray(a).resize((128,128),Image.Resampling.BICUBIC),(l,y))
                    label(l+64,y+149,f"{m['terms'][k][c][j]:+.2f}",19,True,INK,'mm')
    label(35,1493,'Отрыв = сумма вкладов H + разность смещений b. Соперник выбирается заново в каждой строке.',21,True)
    label(35,1542,'Зелёный прогноз верен, красный ошибочен. Поля от −1 (синий) до +1 (красный). Вход 5×5.',21,False,GRAY)
    img.save(STUDY.root/name)
    return record


def main():
    items = []
    for seed,test in zip(STUDY.starts,TESTS):
        banks = [r for r in STUDY.read('parallel_0.json') if r['seed']==seed]
        x,valid,*_ = pairs(test)
        v = variants(x)
        common,equal = [classify(logits(banks[1],v[k])[0]) for k in ('common','equal')]
        masks = [equal['line_only'][0],equal['cross_only'][0],
                 equal['both'][0]&~equal['both'][1],equal['both'][0]!=common['both'][0]]
        available = valid[1].copy()
        for mask in masks:
            i = int(np.flatnonzero(mask&available)[0])
            available[i] = False
            views = np.stack([v['common'][0,i],*v['equal'][:2,i]])
            items.append(sheet(banks,test,i,views))
    STUDY.write('energy_gallery.json',items)


if __name__=='__main__':
    main()
