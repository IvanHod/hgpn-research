"""Window-major lifting of four ring+ fields per tile to the global raster."""
import json
import numpy as np
from .residual import setup
from .model import rate, sigmoid
from .run import out

CENTERS = np.array([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]])


def split(images):
    b = len(images)
    return images.reshape(b,2,7,2,7).transpose(0,1,3,2,4).reshape(b,4,49)


def lift(local):
    b,tiles,h,pixels = local.shape
    assert tiles==4 and pixels==49
    values = np.eye(4)[None,:,None,:,None]*local[:,:,:,None,:]
    return values.reshape(b,4*h,2,2,7,7).transpose(0,1,2,4,3,5).reshape(b,4*h,196)


def checkpoint(seed):
    rows = json.loads((out/'residual.json').read_text())['runs']
    row = next(r for r in rows if r['name']=='parallel' and r['seed']==seed)
    layer = setup('parallel',seed)[0]
    q,u = map(np.asarray,row['weights'][:2])
    return layer,q,rate(layer,u)


def encode(images,model):
    layer,q,alpha = model
    j = layer.fields(q)[1].reshape(24,49)
    adapted = q+alpha*(split(images) @ j.T).reshape(len(images),4,4,6)
    return adapted,layer.fields(adapted)[0]


def ring(q,x,y):
    """Independent continuous evaluator on normalized coordinates."""
    a,p,m,w,f,u = np.split(q,6,axis=-1)
    theta = np.pi*(sigmoid(u)-.5)
    phase = 5*np.pi/np.sqrt(2)*sigmoid(f)*(x*np.cos(theta)+y*np.sin(theta))-p
    z = (np.hypot(x,y)/np.sqrt(2)-sigmoid(m))/(.05+.95*sigmoid(w))
    return sigmoid(a)*np.exp(-.5*z*z)*np.cos(phase)


def global_fields(q,x,y):
    result = []
    for i,(cx,cy) in enumerate(CENTERS):
        mask = ((x>=0)==(cx>0)) & ((y>=0)==(cy>0)) & (abs(x)<=1) & (abs(y)<=1)
        result.append(mask*ring(q[:,i],2*(x-cx),2*(y-cy)))
    return np.concatenate(result,axis=1)


def overlaps(q,probes,n,gauss=True):
    """Integrate over each unit-area tile, using local axes in [-1,1]."""
    if gauss:
        axis,weights = np.polynomial.legendre.leggauss(n)
    else:
        axis,weights = (np.arange(n)+.5)*2/n-1,np.full(n,2/n)
    x,y = (v.ravel() for v in np.meshgrid(axis,axis))
    area = np.outer(weights,weights).ravel()/4
    return np.concatenate([(ring(q[:,i],x,y)*area) @ ring(probes,cx+x/2,cy+y/2).T
                           for i,(cx,cy) in enumerate(CENTERS)],axis=1)
