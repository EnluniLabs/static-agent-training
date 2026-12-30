"""Bake the GA light field into a standalone first-person navigation game."""

import base64
from pathlib import Path
import re

import numpy as np

import geometry as g
from ga_light_3d import propagate

WIDTH, HEIGHT = 24, 16
PIXELS = 2 * WIDTH * HEIGHT


def bake():
    flux = propagate()
    illumination = np.sqrt(np.sum(flux**2, axis=0))
    g.WIDTH, g.HEIGHT, g.SAMPLES = WIDTH, HEIGHT, 3
    views = np.zeros((648, 2, HEIGHT, WIDTH))

    def surface_light(x, y, height):
        ix = np.clip(np.rint(12+8*x).astype(int), 0, 88)
        iy = np.clip(np.rint(12+8*y).astype(int), 0, 88)
        return illumination[ix, iy, int(round(13+8*height))]

    for heading, side, dx, dy in g.ray_slopes():
        angle = np.deg2rad(heading*45)
        for cell in range(81):
            ex = cell%9+side*.25*np.cos(angle)
            ey = cell//9+side*.25*np.sin(angle)
            distance = np.full_like(dx, g.EYE_HEIGHT)
            x, y = ex+distance*dx, ey+distance*dy
            visible = (x>=-.5)&(x<8.5)&(y>=-.5)&(y<8.5)
            radiance = np.where(visible, .65*surface_light(x,y,.1), 0.)
            for ox, oy, shape in g.OBJECTS:
                for height in np.linspace(g.OBJECT_HEIGHT, 0, 13):
                    depth = g.EYE_HEIGHT-height
                    px, py = ex+depth*dx, ey+depth*dy
                    hit = (depth<distance)&g.footprint(shape,px-ox,py-oy)
                    if hit.any():
                        # The matte top and sides return less light than the floor.
                        reflectance = .065 if height == g.OBJECT_HEIGHT else .018
                        radiance[hit] = reflectance*surface_light(px[hit],py[hit],height)
                        distance[hit] = depth
            views[heading*81+cell,int(side>0)] = radiance.reshape(HEIGHT,3,WIDTH,3).mean(axis=(1,3))
    reference = np.percentile(views[views>0], 95)
    # Logarithmic exposure retains weak surface detail on a common scale.
    levels = np.rint(15*np.clip(np.log1p(80*views/reference)/np.log1p(80),0,1)).astype(np.uint8)
    assert levels.shape == (648, 2, HEIGHT, WIDTH)
    assert np.unique(levels.reshape(648, PIXELS), axis=0).shape[0] > 100
    assert np.any(levels[:,:,1:,:] != levels[:,:,:-1,:])
    return levels


def main(levels=None):
    root = Path(__file__).parent
    template = (root / "mac-template.html").read_text(encoding="utf-8")
    start = template.index("function view(")
    end = template.index("let pose", start)
    dimensions = f"const eyeWidth={WIDTH}, eyeHeight={HEIGHT}, posePixels={PIXELS}\n"
    template = template[:start] + dimensions + """const rasterWidth=2*eyeWidth+1
function sensorIndex(row,col){
 return row*eyeWidth+col+(col<eyeWidth?0:eyeWidth*eyeHeight-eyeWidth-1)
}
function view(id,p){
 const grid=$(id)
 const ctx=grid.getContext('2d')
 const data=readings(p)
 grid.onpointermove=e=>{
  const rect=grid.getBoundingClientRect()
  const col=Math.floor((e.clientX-rect.left)*rasterWidth/rect.width)
  const row=Math.floor((e.clientY-rect.top)*eyeHeight/rect.height)
  const inView=col>=0&&col<rasterWidth&&col!==eyeWidth&&row>=0&&row<eyeHeight
  grid.title=inView?data[sensorIndex(row,col)]+' / 15':''
 }
 // Lay out both eyes side by side with a one-pixel divider.
 const image=ctx.createImageData(rasterWidth,eyeHeight)
 let lit=false
 for(let row=0;row<eyeHeight;row++){
  for(let col=0;col<rasterWidth;col++){
   const i=(row*rasterWidth+col)*4
   if(col===eyeWidth){
    image.data.set([52,67,75,255],i)
    continue
   }
   const n=data[sensorIndex(row,col)]
   const v=brightness[n]
   image.data[i]=image.data[i+1]=image.data[i+2]=v
   image.data[i+3]=255
   lit ||= n>0
  }
 }
 ctx.putImageData(image,0,0)
 grid.nextElementSibling.hidden=lit
}
""" + template[end:]
    template = template.replace("<title>Eyes · S+</title>", "<title>Maxwell Eyes</title>")
    template = template.replace("<h1>Eyes <small> / S+</small></h1>", "<h1>Maxwell Eyes</h1>")
    for view_id, label in (("now","Current"), ("goal","Target")):
        template, count = re.subn(
            r'<div class="eyes"[^>]+id="'+view_id+r'"[^>]*></div>',
            f'<canvas id="{view_id}" class="sensor-view" width="{2*WIDTH+1}" height="{HEIGHT}" '
            f'aria-label="{label} sensor view"></canvas><strong hidden>All sensors dark</strong>',
            template,
        )
        if count != 1:
            raise ValueError(f"Missing {view_id} sensor view")
    template = template.replace('</style>', '.sensor-view{max-height:none}</style>')
    template = template.replace("Get within one cell", f"Each eye has {WIDTH} columns and {HEIGHT} elevation rows. Get within one cell")
    template = template.replace("function start(){", """function readings(p){return pixels.subarray(p*posePixels,(p+1)*posePixels)}
const brightness=Array.from({length:16},(_,n)=>Math.round(255*Math.sqrt(n/15)))
const eligible=Uint8Array.from({length:648},(_,p)=>{
 let count=0,max=0
 for(const n of readings(p)){count+=n>=2;max=Math.max(max,n)}
 return count>=Math.ceil(.15*posePixels) && max>=5
})
function readable(p){return eligible[p]===1}
function start(){""")
    template = template.replace("distance(pose,target)<=1)", """distance(pose,target)<=1 ||
  !readable(pose) || !readable(target))""", 1)
    landmarks = [9*y+x for x,y,_ in g.OBJECTS]
    lamp = g.LAMP_Y*9+g.LAMP_X
    template = template.replace(" c.strokeStyle='#a6cccb';", f""" c.fillStyle='#91a6b0'
 for(const cell of {landmarks}){{c.fillRect(x(cell)-5,y(cell)-5,10,10)}}
 c.fillStyle='#fff0a0';c.beginPath();c.arc(x({lamp}),y({lamp}),6,0,Math.PI*2);c.fill()
 c.strokeStyle='#a6cccb';""")
    levels = (bake() if levels is None else levels).ravel()
    data = base64.b64encode((levels[::2] | levels[1::2] << 4).tobytes()).decode("ascii")
    template = template.replace("pixels=Uint8Array.from(atob('DATA'),c=>c.charCodeAt(0))",
                                """packed=atob('DATA'), pixels=new Uint8Array(packed.length*2)
for(let i=0;i<packed.length;i++){
 const byte=packed.charCodeAt(i)
 pixels[2*i]=byte&15
 pixels[2*i+1]=byte>>4
}""")
    (root / "Maxwell-Eyes-Playable.html").write_text(template.replace("DATA", data), encoding="utf-8")


if __name__ == "__main__":
    main()
