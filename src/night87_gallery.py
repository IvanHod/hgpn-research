"""One visual sheet per class, training mode and panel."""
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager,colormaps
from .night87 import DEFAULT,grid,ROOT
from .night87_audit import evaluate,views

CLASSES = ['Прямая','Угол','Дуга','Крест']
SLUGS = ['line','angle','arc','cross']
INK = '#152c43'
GRAY = '#496077'
SIZE = 112


@lru_cache(None)
def font(size,bold):
    prop = font_manager.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')
    return ImageFont.truetype(font_manager.findfont(prop),size)


def choose(valid,preds,c):
    # First eligible, then cover correct/incorrect cases across all banks.
    universe = {(k,v) for k,p in enumerate(preds) for v in (True,False)
                if np.any((p[valid]==c)==v)}
    ids = []
    candidates = list(np.flatnonzero(valid))
    def covered(i):
        return {(k,bool(p[i]==c)) for k,p in enumerate(preds)}
    while len(ids)<4:
        i = max(candidates,key=lambda j:len(covered(j)&universe)) if ids else candidates[0]
        ids.append(int(i))
        candidates.remove(i)
        universe -= covered(i)
    return ids


def fields(row,x,initial):
    layer,p,z,q,_ = evaluate(row,x,initial)
    grid(layer,n=72)
    return layer.fields(p[0])[0],layer.fields(q)[0],z.argmax(-1)


def render(seed,mode,aug,c,ids,x,models,root=ROOT,title=None):
    canvas = Image.new('RGB',(1440,1920),'#eef3f6')
    draw = ImageDraw.Draw(canvas)
    def text(x,y,s,n=20,b=False,color=INK,anchor='lm'):
        draw.text((x,y),s,font=font(n,b),fill=color,anchor=anchor)
    def paste(a,left,top):
        rgb = colormaps['RdBu_r']((a.reshape(72,72)+1)/2,bytes=True)[...,:3]
        canvas.paste(Image.fromarray(rgb).resize((SIZE,SIZE),Image.Resampling.BICUBIC),(left,top))
    draw.rectangle((0,0,1440,110),fill=INK)
    kind = title or ('Параллельно' if mode=='parallel' else 'По остатку')
    label = 'со сдвигами' if aug else 'без сдвигов'
    text(36,39,f'{CLASSES[c]}   /   W2 и W4     •     {kind}     •     обучение {label}',32,True,'white')
    text(37,83,f'Seed {seed}    /    5×5    /    одна строка — один вход для обеих моделей',21,False,'#b9dbe3')
    draw.rounded_rectangle((20,176,1420,417),14,fill='white')
    text(42,236,'Начальная база',22,True)
    text(42,354,'Обученная база',22,True)
    text(38,145,'Состояние',20,True,GRAY)
    text(242,145,'Вход',20,True,GRAY)
    for j,i in enumerate(ids):
        top = 432+360*j
        draw.rounded_rectangle((20,top,1420,top+352),14,fill='white')
        for k,title in enumerate(('До обучения','После обучения','Сдвиг +0,5 px')):
            r = int(k==2)
            y = top+118*k+3
            text(40,y+39,title,19,True)
            text(40,y+74,f'№{i}',19,False,GRAY)
            tile = Image.fromarray(np.uint8(255*x[r,i].reshape(5,5)))
            canvas.paste(tile.resize((92,92),Image.Resampling.NEAREST),(224,y+10))
    for w,offset in [(2,346),(4,760)]:
        data = models[mode,aug,w]
        text(offset,145,f'W{w}  прогноз',18,True,GRAY)
        for h in range(w):
            left = offset+145+123*h
            text(left+56,145,f'H{h+1}',21,True,INK,'mm')
            for k in range(2):
                paste(data[k][0][h],left,182+118*k)
            for j,i in enumerate(ids):
                for k in range(3):
                    b = int(k>0)
                    r = int(k==2)
                    y = 435+360*j+118*k
                    paste(data[b][1][r,i][h],left,y)
                    if not h:
                        pred = data[b][2][r,i]
                        text(offset,y+40,CLASSES[pred],20,True)
                        text(offset,y+74,'Верно' if pred==c else 'Ошибка',18,True,
                             '#007463' if pred==c else '#bf4018')
    bar = colormaps['RdBu_r'](np.linspace(0,1,220)[None,:],bytes=True)[...,:3]
    canvas.paste(Image.fromarray(bar).resize((220,16)),(78,1884))
    text(34,1892,'−1',19)
    text(309,1892,'+1',19)
    text(400,1892,'Белый = 0     •     Входы от 0 до 1     •     Сдвиг вправо с повторной отрисовкой',20,False,GRAY)
    name = f'{seed}_{mode}_{int(aug)}_{SLUGS[c]}.png'
    canvas.save(root/name)
    return name


def main(study=DEFAULT):
    read,write = study.read,study.write
    doc = []
    for seed in study.starts:
        x,ok,y = views(seed,study)
        X = x[:2]
        models = {}
        for mode in ['parallel','sequential']:
            for aug in (0,1):
                for row in read(f'{mode}_{aug}.json'):
                    if row['seed']==seed:
                        models[mode,aug,row['w']] = row
        preds = [evaluate(row,X)[2][0].argmax(1) for row in models.values()]
        ids = [choose(ok[1]&(y==c),preds,c) for c in range(4)]
        selected = np.array(ids).ravel()
        for key,row in models.items():
            data = []
            for initial in (True,False):
                base,h,p = fields(row,X[:,selected],initial)
                data.append((base,dict(((k,int(i)),h[k,j]) for j,i in enumerate(selected) for k in range(2)),
                             dict(((k,int(i)),p[k,j]) for j,i in enumerate(selected) for k in range(2))))
            models[key] = data
        for mode in ['parallel','sequential']:
            for aug in (0,1):
                for c,indices in enumerate(ids):
                    name = render(seed,mode,aug,c,indices,X,models,study.root)
                    doc.append(dict(file=name,seed=seed,mode=mode,aug=aug,truth=c,ids=indices,
                        predictions={str(w):[[int(models[mode,aug,w][b][2][r,i]) for b,r in
                            [(0,0),(1,0),(1,1)]] for i in indices] for w in (2,4)}))
    write('examples.json',doc)


if __name__=='__main__':
    main()
