"""Four cases per panel, selected on W4, displayed alongside the paired W2."""
import numpy as np
from PIL import Image,ImageDraw
from matplotlib import colormaps
from .night87_gallery import font,CLASSES,INK,GRAY
from .night87_audit import evaluate
from .night87 import grid
from .night90_leader import STUDY,panel,TESTS,decompose


def cases(seed,test):
    ids,views = panel(test)
    x = views['fixed']
    banks = [r for r in STUDY.read('parallel_0.json') if r['seed']==seed]
    z,_,leader,_ = decompose(banks[1],x)
    switch = leader[1:]!=leader[0]
    flip = (z[1:].argmax(-1)!=z[0].argmax(-1)).any(-1)
    used = np.zeros(len(ids),bool)
    for change in (False,True):
        for altered in (False,True):
            mask = (switch==change)&(flip==altered)&~used
            i,d = np.argwhere(mask.T)[0]
            used[i] = True
            yield banks,int(ids[i]),int(d+1),x[[0,d+1],i]


def sheet(banks,index,d,x,test):
    seed = banks[0]['seed']
    file = f'leader_{seed}_{index}.png'
    record = dict(file=file,seed=seed,test=test,index=index,direction=d)
    direction = ['','вправо','влево','вниз','вверх'][d]
    img = Image.new('RGB',(1540,1170),'#edf2f6')
    draw = ImageDraw.Draw(img)
    def text(x,y,s,size=20,b=False,c=INK,anchor='lm'):
        draw.text((x,y),s,font=font(size,b),fill=c,anchor=anchor)
    draw.rectangle((0,0,1540,108),fill=INK)
    text(34,33,f'Угол и дуга    /    №{index}     •     сдвиг на 0,5 px {direction}',32,True,'white')
    text(35,78,f'Seed {seed}    /    тест {test}    /    параллельно без аугментации    /    норма всех входов {np.linalg.norm(x[0,0]):.3f}',21,False,'white')
    for k in range(2):
        top = 163+430*k
        draw.rounded_rectangle((20,top,1520,top+416),16,fill='white')
        for j in range(2):
            y = top+19+j*157
            text(34,y+45,CLASSES[j+1],22,True)
            text(34,y+81,['Исходный','Сдвинутый'][k],18,False,GRAY)
            img.paste(Image.fromarray(np.uint8(255*x[k,j].reshape(5,5))).resize((120,120),Image.Resampling.NEAREST),(159,y))
        text(34,top+355,'Вклады в Δ',22,True)
    for left,r in zip((304,777),banks):
        z,gap,leader,restored = decompose(r,x[:,None])
        pred = z[:,0].argmax(-1)
        lead = leader[:,0]
        after = restored[0,0,:,int(lead[0]),:].argmax(-1)
        layer,_,_,q,_ = evaluate(r,x)
        h = grid(layer,n=72).fields(q)[0]
        w = r['w']
        record[str(w)] = dict(pred=pred.tolist(),leader=(lead+1).tolist(),gap=gap[:,0].tolist(),restored=after.tolist())
        text(left,136,f'W{w}   прогноз',21,True)
        for i in range(w):
            l = left+163+141*i
            text(l+64,136,f'H{i+1}',22,True,GRAY,'mm')
            for k in range(2):
                top = 163+430*k
                if i==lead[k]:
                    draw.rounded_rectangle((l-4,top+7,l+132,top+384),8,fill='#ffe3a3')
                for j in range(2):
                    y = top+19+j*157
                    rgb = colormaps['RdBu_r']((h[k,j,i].reshape(72,72)+1)/2,bytes=True)[...,:3]
                    img.paste(Image.fromarray(rgb).resize((128,128),Image.Resampling.BICUBIC),(l,y))
                    if not i:
                        p = pred[k,j]
                        text(left,y+40,CLASSES[p],22,True,'#007463' if p==j+1 else '#b63526')
                        text(left,y+78,f'D {z[k,0,j,2]-z[k,0,j,1]:+.3f}',19)
                text(l+64,top+355,f'{gap[k,0,i]:+.3f}',21,True,INK,'mm')
                if not i:
                    text(left,top+355,f'Δ {gap[k,0].sum():+.3f}',21,True)
        text(left,1041,f'W{w}   H{lead[0]+1}   →   {CLASSES[after[0]]} / {CLASSES[after[1]]}',20,True)
    text(33,1041,'Возврат исходной H',20,True)
    text(34,1093,'D = логит дуги − логит угла.   Δ = D на дуге − D на угле.   Золотой фон выделяет максимальный по модулю вклад.',20)
    text(34,1133,'Поля от −1 (синий) до +1 (красный). Зелёный прогноз верен, красный ошибочен. Внизу прогнозы после замены H.',20)
    img.save(STUDY.root/file)
    return record


if __name__=='__main__':
    STUDY.write('leader_gallery.json',[sheet(*case,t) for s,t in zip(STUDY.starts,TESTS)
                                       for case in cases(s,t)])
