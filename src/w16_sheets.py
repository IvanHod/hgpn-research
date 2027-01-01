"""Render analytic fields on the same support as the 5x5 input."""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps, font_manager
from .w16_gallery import ROOT, MODELS, NAMES, SLUGS, load, grid, audit

INK = '#152c43'
SLATE = '#415c72'
TEAL = '#006c65'
RED = '#b03b21'
SIZE = 140
CM = colormaps['RdBu_r']


@lru_cache(None)
def font(n,bold):
    prop = font_manager.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')
    return ImageFont.truetype(font_manager.findfont(prop),n)


def color(a,limit=1):
    assert np.nanmax(abs(a))<=limit+1e-10
    rgb = CM((a/limit+1)/2,bytes=True)[...,:3].copy()
    rgb[np.isnan(a)] = [162,172,184]
    return Image.fromarray(rgb)


def sheet(path,title,sub,labels,sets):
    # Two groups of eight fixed indices. No normalization by tile.
    canvas = Image.new('RGB',(1560,1510),'#f3f6fa')
    pen = ImageDraw.Draw(canvas)
    def text(x,y,s,n=22,b=False,c=INK,anchor='lm'):
        pen.text((x,y),s,font=font(n,b),fill=c,anchor=anchor)
    pen.rectangle((0,0,1560,128),fill=INK)
    text(38,43,title,34,True,'white')
    text(39,93,sub,21,False,'#d5e8ef')
    for group in range(2):
        top = 145+group*642
        pen.rounded_rectangle((22,top,1538,top+628),radius=16,fill='white')
        for j in range(8):
            h = 8*group+j
            x = 310+149*j
            text(x+70,top+28,f'H{h+1}',23,True,SLATE,'mm')
            for r,(fields,limit) in enumerate(sets):
                a = fields[h].reshape(80,80)
                canvas.paste(color(a,limit).resize((SIZE,SIZE),Image.Resampling.BICUBIC),
                             (x,top+52+143*r))
        for r,(label,detail,tile,status) in enumerate(labels):
            mid = top+122+143*r
            x = 43
            if tile is not None:
                pic = Image.fromarray(np.uint8(tile.reshape(5,5)*255))
                canvas.paste(pic.resize((90,90),Image.Resampling.NEAREST),(x,mid-45))
                x += 104
            text(x,mid-24,label,20,True)
            text(x,mid+7,detail,19,False,SLATE)
            if status is not None:
                text(x,mid+36,'Верно' if status else 'Ошибка',18,True,TEAL if status else RED)
    canvas.paste(color(np.linspace(-1,1,230)[None,:]).resize((230,18)),(42,1451))
    for x,label in [(42,'−1'),(157,'0'),(271,'+1')]:
        text(x,1485,label,16,False,INK,'mm')
    text(305,1461,'Поля H   −1 … +1',21,True)
    if sets[-1][1]==2:
        text(580,1461,'Разности   −2 … +2',21,True)
        text(882,1461,'Серый участок вне общей области',21,False,SLATE)
    else:
        text(580,1461,'Вход 5×5   •   чёрный 0, белый 1',21,False,SLATE)
    canvas.save(path)


def build(model):
    data = load(*model)
    values = audit(model,data)
    layer,q0,q,before,after,x,y,pred,valid,ids = data
    cycle,seed,_ = model
    dest = ROOT/str(seed)
    def fields(params,dx=0):
        return grid(layer,dx,n=80).fields(params)[0]
    first,last = fields(q0),fields(q)
    for c,slug in enumerate(SLUGS):
        title = f'{NAMES[c]}   /   W16     •     цикл {cycle}     •     seed {seed}'
        ix = ids[c]
        a,b = fields(after[:,ix])
        i = ix[0]
        sheet(dest/f'1_{slug}.png','01     База и адаптация     /     '+title,
              f'Один вход №{i} для обеих адаптаций. Старт восстановлен по seed. База показана до применения входа.',
              [('Начальная база','Без входа',None,None),
               ('Обученная база','Без входа',None,None),
               ('До обучения','Адаптация',x[0,i],None),
               ('Обученная','Адаптация',x[0,i],None)],
              [(v,1) for v in (first,last,fields(before[4*c]),a[0])])
        def label(j,i,name):
            return (name,NAMES[pred[j,i]],x[j,i],bool(pred[j,i]==c))
        sheet(dest/f'2_{slug}.png','02     Разные входы     /     '+title,
              'Обученные адаптированные поля. Слева вход, номер тестовой фигуры и прогноз сохранённой Linear.',
              [label(0,i,f'№{i}') for i in ix],[(v,1) for v in a])
        for j,i in enumerate(ix):
            delta = (fields(after[1,i],.5)-a[j]).reshape(16,80,80)
            delta[:,:,72:] = np.nan
            sheet(dest/f'3_{slug}_{j+1}.png','03     Сдвиг     /     '+title+f'     /     №{i}',
                  'Сдвиг вправо на 0,5 px. Для компенсации сдвинутое поле вычислено в точке u + (0,5 px, 0).',
                  [label(0,i,'Исходный'),label(1,i,'+0,5 px'),
                   ('Разность','После − до',None,None),
                   ('С компенсацией','На общей области',None,None)],
                  [(a[j],1),(b[j],1),(b[j]-a[j],2),(delta,2)])
    return values,ids


if __name__=='__main__':
    for m in MODELS:
        build(m)
