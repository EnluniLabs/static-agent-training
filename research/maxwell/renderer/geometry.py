"""Bake two grayscale perspective views per pose, including occlusion by raised objects."""
from pathlib import Path
import re
import numpy as np

WIDTH, HEIGHT = 9, 6
SAMPLES = 3
LAMP_X, LAMP_Y, LAMP_HEIGHT, POWER = 3, 4, 5., 8000.
EYE_HEIGHT = 1.25
OBJECT_HEIGHT = .18
OBJECTS = ((1, 2, 'disk'), (6, 2, 'square'), (2, 6, 'triangle'),
           (6, 7, 'cross'), (4, 4, 'ring'))


def footprint(shape, x, y):
    if shape == 'disk':
        return x*x+y*y <= .48**2
    if shape == 'square':
        return (abs(x) <= .44) & (abs(y) <= .44)
    if shape == 'triangle':
        return (y <= .46) & (y >= -.46) & (abs(x) <= (y+.46)*.52)
    if shape == 'cross':
        return (np.maximum(abs(x),abs(y)) <= .48) & (np.minimum(abs(x),abs(y)) <= .18)
    if shape == 'ring':
        return (x*x+y*y <= .49**2) & (x*x+y*y >= .25**2)
    raise ValueError(shape)


def light(x, y, z=0):
    h = LAMP_HEIGHT-z
    return POWER*h / ((x-LAMP_X)**2 + (y-LAMP_Y)**2 + h*h)**1.5


def ray_slopes():
    # Preserve the original 4:3 field of view with fewer samples.
    u = (np.arange(WIDTH*SAMPLES)+.5)/(WIDTH*SAMPLES)
    v = (np.arange(HEIGHT*SAMPLES)+.5)/(HEIGHT*SAMPLES)
    half_width = np.tan(np.deg2rad(39))
    horizontal = (2*u-1)*half_width
    vertical = (2*v[:,None]-1)*half_width*0.75
    pitch = np.deg2rad(39.5)
    forward = np.cos(pitch)-vertical*np.sin(pitch)
    down = np.sin(pitch)+vertical*np.cos(pitch)
    for heading in range(8):
        for side in (-1,1):
            yaw = np.deg2rad(45*heading+side*35)
            dx = (forward*np.sin(yaw)+horizontal*np.cos(yaw))/down
            dy = (-forward*np.cos(yaw)+horizontal*np.sin(yaw))/down
            yield heading, side, dx, dy


def render(cell, heading, side, dx, dy):
    angle = np.deg2rad(heading*45)
    ex = cell%9 + side*.25*np.cos(angle)
    ey = cell//9 + side*.25*np.sin(angle)
    x, y = ex+EYE_HEIGHT*dx, ey+EYE_HEIGHT*dy
    visible = (x>=-.5) & (x<8.5) & (y>=-.5) & (y<8.5)
    brightness = np.where(visible, light(x,y)*.55, 0.)
    # Trace down from the object's top, stopping at the first covered surface.
    covered = np.zeros_like(visible)
    for ox,oy,shape in OBJECTS:
        if cell == oy*9+ox:
            continue
        for z in np.linspace(OBJECT_HEIGHT,0,13):
            px,py = ex+(EYE_HEIGHT-z)*dx, ey+(EYE_HEIGHT-z)*dy
            hit = footprint(shape,px-ox,py-oy) & ~covered
            if hit.any():
                brightness[hit] = light(px[hit],py[hit],z) * (.14 if z==OBJECT_HEIGHT else .055)
                covered |= hit
    # Average subpixels, then quantize the reflected radiance to 16 levels.
    pixels = brightness.reshape(HEIGHT,SAMPLES,WIDTH,SAMPLES).mean(axis=(1,3))
    return np.clip(np.rint(pixels*15/180),0,15).astype(np.uint8)


def bake():
    images=np.empty((648,2,HEIGHT,WIDTH),dtype=np.uint8)
    for heading,side,dx,dy in ray_slopes():
        for cell in range(81):
            images[heading*81+cell,int(side>0)]=render(cell,heading,side,dx,dy)
    return images


def write_world(images):
    root=Path(__file__).parent
    assets=root/'assets'
    assets.mkdir(exist_ok=True)
    (assets/'views.bin').write_bytes(images.tobytes())
    # Use the same geometry for the post-round map.
    u=(np.arange(24)+.5)/24-.5
    masks=np.array([footprint(shape,u[None,:],u[:,None]) for _,_,shape in OBJECTS],dtype=np.uint8)
    (assets/'shapes.bin').write_bytes(masks.tobytes())
    raw=list(map(int,(root/'original_tasks.txt').read_text().split(',')))
    tasks=[]
    for a,b in zip(raw[::2],raw[1::2]):
        for shift in (0,1):
            start=(2*(a//81)+shift)*81+a%81
            goal=(2*(b//81)+shift)*81+b%81
            if abs(start%9-goal%9)>1:
                tasks.extend((start,goal))
    path=root/'World.java'
    source=path.read_text()
    source=re.sub(r'    static short\[\] loadViews\(\) .*\n    static final short\[\] VIEWS = loadViews\(\);\n','',source)
    source=re.sub(r'    static final int\[\] TINTS = .*\n','',source)
    source=re.sub(r'TASKS = [{][0-9,]+[}]','TASKS = {'+','.join(map(str,tasks))+'}',source)
    path.write_text(source)
    print('Puzzles',len(tasks)//2,'distinct views',len(set(i.tobytes() for i in images)))
    print('Fully dark views',sum(not i.any() for i in images))


if __name__=='__main__':
    images=bake()
    write_world(images)
