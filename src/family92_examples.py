"""Show the same fully visible translations in two equal-size W4 banks."""
from PIL import Image, ImageDraw
from matplotlib import colormaps
import numpy as np
from .family92_axis import cases, STUDY, views, evaluate
from .family91 import grid
from .night87_gallery import font, INK, GRAY, CLASSES


def sheet(seed,index,x,c,models):
    im = Image.new('RGB',(1536,1024),'#edf3f6')
    draw = ImageDraw.Draw(im)

    def text(x,y,s,size=21,bold=False,color=INK):
        draw.text((x,y),s,font=font(size,bold),fill=color,anchor='lm')

    draw.rectangle((0,0,1536,108),fill=INK)
    text(30,34,f'{CLASSES[c]} №{index}    /    перенос на 0,5 px    /    W4 без обучающих сдвигов',32,True,'white')
    text(30,80,f'Seed {seed}    •    жёлтым выделена ведущая H исходного ответа    •    X вправо, Y вниз',21,False,'#c4e1ef')
    text(30,153,'Вход 5×5',22,True)
    for j,label in enumerate(['Центр','Вправо','Влево','Вниз','Вверх']):
        top = 205+j*140
        draw.rounded_rectangle((14,top,1520,top+131),radius=14,fill='white')
        text(28,top+64,label,19,True)
        a = np.uint8(255*x[j,index].reshape(5,5))
        im.paste(Image.fromarray(a).resize((100,100),Image.Resampling.NEAREST),(122,top+15))
    for (row,d),name,left in zip(models,['ring+','Габор'],[252,890]):
        layer,_,z,q,_ = evaluate(row,x[:,[index]])
        h = grid(layer,n=72).fields(q)[0][:,0]
        leader = d['leader'][index]
        label = 'XY'[d['axis'][index]]
        text(left,135,f'{name}    •    H{leader+1} ближе к оси {label}',23,True)
        for i in range(4):
            text(left+197+i*113,178,f'H{i+1}',18,True,GRAY)
        for j in range(5):
            top = 205+j*140
            pred = z[j,0].argmax()
            text(left,top+39,CLASSES[pred],21,True,'#007463' if pred==c else '#bb391c')
            change = abs(np.angle(np.exp(1j*(q[j,0,leader,1]-q[0,0,leader,1]))))
            text(left,top+86,f'|Δφ| {change:.3f}',19)
            for i in range(4):
                l = left+155+113*i
                if i==leader:
                    draw.rounded_rectangle((l-4,top+8,l+109,top+122),6,fill='#ffcb4b')
                pixels = colormaps['RdBu_r']((h[j,i].reshape(72,72)+1)/2,bytes=True)[...,:3]
                im.paste(Image.fromarray(pixels).resize((105,105),Image.Resampling.BICUBIC),(l,top+13))
    rx,ry = models[0][1]['raster'][index]
    text(30,930,f'RMS изменения растра по X {rx:.3f}    /    по Y {ry:.3f}     •     |Δφ| — изменение фазы исходной ведущей H в радианах',20,True)
    text(30,978,'Поля от −1 (синий) до +1 (красный), белый — ноль. Зелёный ответ верен, красный ошибочен.',21)
    file = f'axis_{seed}_{index}.png'
    im.save(STUDY.root/file)
    return file


def main():
    gallery = []
    for i,seed in enumerate(STUDY.starts):
        ds = views(seed,STUDY)
        x,mask,y = ds
        rows = STUDY.read(f'runs_{i}_0.json')
        models = [(r,cases(r,ds)) for r in rows if r['mode'] in ('ring','gabor')
                  and r['w']==4 and r['seed']==seed]
        assert [r['mode'] for r,_ in models]==['ring','gabor']
        a,b = [d for _,d in models]
        valid = mask.all(0)&a['correct']&b['correct']
        agree = b['axis']==b['raster'].argmax(1)
        for c in (0,2):
            for same in (True,False):
                possible = np.flatnonzero(valid&(y==c)&(agree==same))
                if not len(possible):
                    continue
                idx = int(possible[0])
                file = sheet(seed,idx,x,c,models)
                gallery.append(dict(seed=seed,index=idx,truth=c,agree=same,file=file))
    STUDY.write('directions.json',gallery)


if __name__=='__main__':
    main()
