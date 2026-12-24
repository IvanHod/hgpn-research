"""Stroke distances in coordinates where one image spans [-1,1]^2."""
import numpy as np
from PIL import Image

NAMES = ('line', 'angle', 'arc', 'cross', 'T', 'Y', 'loop', 'separate', 'blank', 'composition')


def sample(count, seed, classes=4):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.repeat(np.arange(classes), count))
    # label, orientation, center x/y, radius, stroke diameter, peak, half-angle
    args = rng.uniform([-np.pi, -.12, -.12, .53, .22, .72, .57],
                       [np.pi, .12, .12, .72, .36, 1., 1.03], (len(labels), 7))
    return np.column_stack([labels, args])


def render(rows, size, ss=5):
    out = np.empty((len(rows), size, size))
    axis = (np.arange(size * ss) + .5) * 2 / (size * ss) - 1
    yy, xx = np.meshgrid(axis, axis, indexing='ij')
    for i, (label, theta, dx, dy, r, w, peak, a) in enumerate(rows):
        c, s = np.cos(theta), np.sin(theta)
        x = (xx - dx)*c + (yy - dy)*s
        y = (yy - dy)*c - (xx - dx)*s

        def segment(u, v, lo=-r, hi=r):
            return np.hypot(u - np.clip(u, lo, hi), v)

        def ray(b):
            return segment(x*np.cos(b)+y*np.sin(b), y*np.cos(b)-x*np.sin(b), 0, r)

        if label == 0:
            d = segment(x, y)
        elif label == 1:
            t = y + .5*r/np.tan(a)
            u = np.abs(x)
            d = segment(u*np.sin(a)+t*np.cos(a), u*np.cos(a)-t*np.sin(a), 0, r/np.sin(a))
        elif label == 2:
            # circular arc passing through (+/-r, h/2) and (0,-h/2)
            h = r * (.65 + .3*a)
            radius = (r*r+h*h)/(2*h)
            t = y + h/2 - radius
            b = np.clip(np.arctan2(x, -t), -2*np.arctan(h/r), 2*np.arctan(h/r))
            d = np.hypot(x-radius*np.sin(b), t+radius*np.cos(b))
        elif label == 3:
            d = np.minimum(segment(x, y), segment(y, x))
        elif label == 4:
            d = np.minimum(segment(x, y+r/2), segment(y, x, -r/2, r))
        elif label == 5:
            d = np.minimum.reduce([ray(b) for b in (0, 2*np.pi/3, -2*np.pi/3)])
        elif label == 6:
            d = np.abs(np.hypot(x, y)-r)
        elif label == 7:
            d = segment(x, np.abs(y)-.55*r)
        elif label == 8:
            out[i] = 0
            continue
        elif label == 9:
            d = np.minimum(np.abs(np.hypot(x+.45*r, y)-.4*r), segment(y, x-.65*r))
        else:
            raise ValueError(label)
        out[i] = peak * (d <= w/2).reshape(size, ss, size, ss).mean((1, 3))
    return out


def gallery(images, path, scale=12, signed=False):
    rows, cols, n, _ = images.shape
    if signed:
        images = .5 + .5*images/max(abs(images).max(), 1e-10)
    tiles = np.pad(images, ((0,0),(0,0),(0,1),(0,1)), constant_values=.25)
    canvas = tiles.transpose(0,2,1,3).reshape(rows*(n+1), cols*(n+1))
    pic = Image.fromarray(np.uint8(255*np.clip(canvas, 0, 1)))
    pic.resize((pic.width*scale, pic.height*scale), Image.Resampling.NEAREST).save(path)
