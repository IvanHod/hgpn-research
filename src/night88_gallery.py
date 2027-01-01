"""Explain the arc-minus-angle contrast in matched pairs."""
from PIL import Image,ImageDraw
from matplotlib import colormaps
import numpy as np
from .night87_gallery import font,CLASSES,INK,GRAY
from .night87_audit import evaluate
from .night87 import grid
from .night88_pairs import STUDY,SEEDS,pairs,logits


def examples(seed,test):
    x,valid,similar,_ = pairs(test)
    ok = valid[1]&similar[1]
    models = [r for r in STUDY.read('parallel_0.json') if r['seed']==seed]
    data = [logits(r,x[:2]) for r in models]
    correct = [(z.argmax(-1)==[1,2]).all(-1) for z,_ in data]
    z = data[1][0]
    gap = np.diff(z[...,2]-z[...,1],axis=-1)[...,0]
    candidates = [correct[1][0]&~correct[0][0],correct[0][0]&~correct[1][0],
                  (gap[0]>0)&~correct[1][0],(gap[0]>0)&(gap[1]<0)]
    selected = []
    for mask in candidates:
        ix = np.flatnonzero(ok&mask)
        if ix.size:
            selected.append(int(ix[0]))
            ok[ix[0]] = False
    return x,models,data,selected


def sheet(seed,test):
    x,models,data,ids = examples(seed,test)
    records = []
    for i in ids:
        img = Image.new('RGB',(1570,1060),'#eff4f7')
        draw = ImageDraw.Draw(img)
        def text(x,y,s,n=22,bold=False,color=INK,anchor='lm'):
            draw.text((x,y),s,font=font(n,bold),fill=color,anchor=anchor)
        draw.rectangle((0,0,1570,108),fill=INK)
        text(35,36,f'Угол и дуга    /    пара №{i}     •     seed {seed}     •     тест {test}',32,True,'white')
        text(35,79,'Одинаковые параметры отрисовки    /    параллельная адаптация    /    обучение без сдвигов',21,False,'#c4dce8')
        text(38,145,'Вход 5×5',21,True)
        for d in range(2):
            top = 175+395*d
            draw.rounded_rectangle((20,top,1550,top+380),15,fill='white')
            for c in range(2):
                y = top+16+162*c
                text(38,y+42,CLASSES[c+1],21,True)
                text(38,y+78,['Исходный','+0,5 px'][d],18,False,GRAY)
                tile = Image.fromarray(np.uint8(255*x[d,i,c].reshape(5,5)))
                img.paste(tile.resize((120,120),Image.Resampling.NEAREST),(170,y))
            text(38,top+345,'Вклад в разрыв',21,True)
        record = dict(seed=seed,test=test,index=i)
        for r,(z,part),start in zip(models,data,[315,815]):
            w = r['w']
            layer,_,_,q,_ = evaluate(r,x[:2,i])
            h = grid(layer,n=72).fields(q)[0]
            text(start,145,f'W{w}   прогноз',21,True)
            contrib = part[:,i,1]-part[:,i,0]
            record[str(w)] = dict(pred=z[:,i].argmax(-1).tolist(),contributions=contrib.tolist())
            for j in range(w):
                left = start+167+j*140
                text(left+64,145,f'H{j+1}',21,True,GRAY,'mm')
                for d in range(2):
                    top = 175+395*d
                    for c in range(2):
                        y = top+16+162*c
                        rgb = colormaps['RdBu_r']((h[d,c,j].reshape(72,72)+1)/2,bytes=True)[...,:3]
                        img.paste(Image.fromarray(rgb).resize((128,128),Image.Resampling.BICUBIC),(left,y))
                        if j==0:
                            pred = z[d,i,c].argmax()
                            text(start,y+36,CLASSES[pred],21,True,'#007463' if pred==c+1 else '#bc351c')
                            text(start,y+79,f'D {z[d,i,c,2]-z[d,i,c,1]:+.3f}',20)
                    text(left+64,top+345,f'{contrib[d,j]:+.3f}',21,True,INK,'mm')
                    if j==0:
                        text(start,top+345,f'Δ {contrib[d].sum():+.3f}',21,True)
        text(35,987,'D = логит дуги − логит угла.    Δ = D на дуге − D на угле.    При Δ > 0 порядок верен.',21,True)
        text(35,1027,'Прогнозы Linear по четырём классам. Зелёный — верно, красный — ошибка. Поля от −1 (синий) до +1 (красный).',20)
        name = f'pair_{seed}_{i}.png'
        img.save(STUDY.root/name)
        records.append(dict(file=name,**record))
    return records


if __name__=='__main__':
    STUDY.write('pairs_gallery.json',sum([sheet(s,t) for s,t in zip(STUDY.starts,SEEDS)],[]))
