"""7x7 physical navigation; opaque 9-wire motors, 24-bit local sensory signal."""
import random
from types import MappingProxyType
from .agent_z import Feedback
from .agent_z_environment import balanced_signed

LOWER=-3;UPPER=3;SIZE=7
VECTORS=tuple((dx,dy) for dx in range(-1,2) for dy in range(-1,2))
def encode(point):
 if len(point)!=2 or any(type(v)is not int or not LOWER<=v<=UPPER for v in point):raise ValueError('Grid coordinates must be integers in -3..3')
 return (point[1]-LOWER)*SIZE+point[0]-LOWER
def decode(index):
 if type(index)is not int or not 0<=index<49:raise ValueError('Expected grid cell index 0..48')
 return (index%SIZE+LOWER,index//SIZE+LOWER)

def task_split(seed=7):
 # Whole D4 orbits keep left/right/up/down and rotations balanced.
 orbits={}
 for i in range(49):
  x,y=decode(i);key=tuple(sorted((abs(x),abs(y))));orbits.setdefault(key,[]).append(i)
 keys=sorted(orbits);random.Random(f'grid2d:split:{seed}').shuffle(keys);held=[]
 for k in keys:
  if len(held)<10:held+=orbits[k]
 return dict(training=sorted(set(range(49))-set(held)),assessment=sorted(held))
def sample_tasks(seed,count,goals=None):
 goals=tuple(range(49)) if goals is None else tuple(goals)
 if type(count)is not int or count<1 or not goals or any(type(g)is not int or not 0<=g<49 for g in goals):raise ValueError('Invalid grid task sampling')
 rng=random.Random(seed);result=[]
 for _ in range(count):
  g=rng.choice(goals);x=rng.randrange(48);result.append((x+(x>=g),g))
 return result

class Grid2D:
 environment='grid-2d'
 def __init__(self,*,encoding_seed=0):
  order=list(range(9));random.Random(f'moves:{encoding_seed}').shuffle(order)
  self.actions=MappingProxyType({bytes([112+i]):code for i,code in enumerate(order)});self.done=True
 def reset(self,task):
  start,goal=task;decode(start);decode(goal);self.position=start;self.goal=goal;self.remaining=12;self.done=start==goal;self.round=0;return self.measurement()
 def measurement(self):
  x,y=decode(self.position);gx,gy=decode(self.goal);cells=0
  for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
   xx,yy=x+dx,y+dy;v=2 if not LOWER<=xx<=UPPER or not LOWER<=yy<=UPPER else int((xx,yy)==(gx,gy));cells=(cells<<2)|v
  return bytes((balanced_signed(gx-x),balanced_signed(gy-y),cells))
 def interpret(self,signals,*,action_mask=None):
  if self.done:raise RuntimeError('Episode ended')
  signals=tuple(s[-1:] for s in signals)
  if action_mask is not None and len(action_mask)!=len(signals):raise ValueError('Emission mode count mismatch')
  recipients=frozenset(i for i,s in enumerate(signals) if not (action_mask[i] if action_mask is not None else s in self.actions));offset=self.round%len(signals) if signals else 0;self.round+=1
  for k in range(len(signals)):
   i=(offset+k)%len(signals)
   if i in recipients:continue
   if signals[i] not in self.actions:raise ValueError('Unknown motor signal')
   x,y=decode(self.position);dx,dy=VECTORS[self.actions[signals[i]]];self.position=encode((max(LOWER,min(UPPER,x+dx)),max(LOWER,min(UPPER,y+dy))));self.remaining-=1;self.done=self.position==self.goal or self.remaining==0
   if self.done:break
  return Feedback(self.measurement() if recipients else None,recipients,self.done,self.position==self.goal)
