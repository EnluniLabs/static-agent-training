from pathlib import Path
import base64
import numpy as np
import geometry as g

g.WIDTH, g.HEIGHT, g.SAMPLES = 18, 12, 4
colors = dict(disk=(1,.17,.12), square=(.12,.55,1), triangle=(.18,1,.32),
              cross=(1,.75,.08), ring=(.85,.2,1))

def render(cell, heading, side, dx, dy):
    angle = np.deg2rad(heading*45)
    ex = cell%9 + side*.25*np.cos(angle)
    ey = cell//9 + side*.25*np.sin(angle)
    x, y = ex+g.EYE_HEIGHT*dx, ey+g.EYE_HEIGHT*dy
    visible = (x>=-.5) & (x<8.5) & (y>=-.5) & (y<8.5)
    rgb = np.repeat(np.where(visible, g.light(x,y)*.55, 0.)[...,None],3,axis=2)
    covered = np.zeros_like(visible)
    for ox,oy,shape in g.OBJECTS:
        if cell == oy*9+ox:
            continue
        for z in np.linspace(g.OBJECT_HEIGHT,0,13):
            px,py = ex+(g.EYE_HEIGHT-z)*dx, ey+(g.EYE_HEIGHT-z)*dy
            hit = g.footprint(shape,px-ox,py-oy) & ~covered
            if hit.any():
                intensity = g.light(px[hit],py[hit],z) * (.14 if z==g.OBJECT_HEIGHT else .055)
                rgb[hit] = intensity[:,None]*colors[shape]
                covered |= hit
    pixels = rgb.reshape(g.HEIGHT,g.SAMPLES,g.WIDTH,g.SAMPLES,3).mean(axis=(1,3))
    return np.clip(np.rint(pixels*15/180),0,15).astype(np.uint8)

def build():
    images = np.empty((648,2,g.HEIGHT,g.WIDTH,3),dtype=np.uint8)
    for heading,side,dx,dy in g.ray_slopes():
        for cell in range(81):
            images[heading*81+cell,int(side>0)]=render(cell,heading,side,dx,dy)
    print('Colored sensors:',np.count_nonzero(np.ptp(images,axis=-1)))
    root=Path(__file__).parent
    template=(root/'mac-template.html').read_text(encoding='utf-8')
    (root/'Eyes.html').write_text(template.replace('DATA',base64.b64encode(images.tobytes()).decode()),encoding='utf-8')

if __name__=='__main__':
    build()
