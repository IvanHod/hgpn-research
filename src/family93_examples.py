"""All seven positions, two equal-budget banks and fixed signed scale."""
from PIL import Image, ImageDraw
from matplotlib import colormaps
import numpy as np
from .family93_stroke import STUDY, SEEDS, evaluate
from .family91 import grid
from .night87_gallery import font, INK, GRAY, CLASSES


def sheet(i,j,d,models):
    seed = STUDY.starts[i]
    im = Image.new('RGB',(1630,1290),'#edf3f6')
    draw = ImageDraw.Draw(im)

    def text(x,y,s,size=21,bold=False,color=INK):
        draw.text((x,y),s,font=font(size,bold),fill=color,anchor='lm')

    draw.rectangle((0,0,1630,108),fill=INK)
    text(30,34,f'Прямая №{j}    /    сдвиг вдоль и поперёк штриха    /    W4 без аугментации',32,True,'white')
    text(30,80,f'Seed {seed}    •    панель {SEEDS[i]}    •    последние две строки подобраны по RMS изменения входа',21,False,'#c4e1ef')
    text(30,155,'Сдвиг',21,True)
    text(218,155,'Растр 5×5',20,True)
    x = d['x'][:,j]
    lengths = [0,.5,.5,.5,.5,*d['length'][:,j]]
    for k,label in enumerate(['Центр','Вдоль +','Вдоль −','Поперёк +','Поперёк −','Подбор +','Подбор −']):
        y = 190+k*140
        draw.rounded_rectangle((14,y,1616,y+131),radius=14,fill='white')
        text(30,y+30,label,21,True)
        text(30,y+66,f'{lengths[k]:.3f} px',19)
        text(30,y+99,f"RMS {d['rms'][k,j]:.4f}",19,False,GRAY)
        a = np.uint8(255*x[k].reshape(5,5))
        im.paste(Image.fromarray(a).resize((100,100),Image.Resampling.NEAREST),(220,y+15))
    for row,name,left in zip(models,['ring+','Габор'],[357,990]):
        layer,_,z,q,_ = evaluate(row,x[:,None])
        h = grid(layer,n=72).fields(q)[0][:,0]
        text(left,155,name,24,True)
        for l in range(4):
            text(left+185+l*116,155,f'H{l+1}',19,True,GRAY)
        for k in range(7):
            y = 190+k*140
            pred = z[k,0].argmax()
            text(left,y+44,CLASSES[pred],21,True,'#007463' if pred==0 else '#bb391c')
            margin = z[k,0,0]-z[k,0,1:].max()
            text(left,y+86,f'Δ {margin:+.3f}',20)
            for l in range(4):
                pixels = colormaps['RdBu_r']((h[k,l].reshape(72,72)+1)/2,bytes=True)[...,:3]
                im.paste(Image.fromarray(pixels).resize((106,106),Image.Resampling.BICUBIC),(left+146+l*116,y+12))
    text(32,1205,'Δ — логит прямой минус максимум остальных. Зелёный ответ верен, красный ошибочен.',22,True)
    text(32,1250,'Поля от −1 (синий) до +1 (красный), белый — ноль. Знаки + и − обозначают противоположные направления.',21)
    file = f'stroke_{seed}_{j}.png'
    im.save(STUDY.root/file)
    return file


def main():
    sheets = []
    for i,seed in enumerate(STUDY.starts):
        rows = STUDY.read(f'runs_{i}_0.json')
        models = [r for r in rows if r['seed']==seed and r['w']==4 and r['mode'] in ('ring','gabor')]
        assert [r['mode'] for r in models]==['ring','gabor']
        with np.load(STUDY.root/f'stroke_{i}.npz') as d:
            p = np.stack([d[f'{m}4_0_{seed}_pred'] for m in ('ring','gabor')])
            valid = d['valid']&(p[:,0]==0).all(0)
            lost = (p[:,5:]!=0).any(1)
            for a,b in ((False,False),(True,False),(False,True),(True,True)):
                ix = np.flatnonzero(valid&(lost[0]==a)&(lost[1]==b))
                if len(ix):
                    j = int(ix[0])
                    sheets.append(dict(seed=seed,index=j,ring=a,gabor=b,file=sheet(i,j,d,models)))
    STUDY.write('selected.json',sheets)


if __name__=='__main__':
    main()
