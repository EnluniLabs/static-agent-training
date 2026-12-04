"""Finite checks of the proposed SK-coded coherent simulator, not a universality proof."""
from static_agent_training.reduction import redexes,contract
from static_agent_training.initialize import is_closed,node_count

def V(x):return ('v',x)
def A(f,x):return ('a',f,x)
def L(x,b):return ('l',x,b)
def apps(f,*xs):
 for x in xs:f=A(f,x)
 return f
def lam(xs,b):
 for x in reversed(xs):b=L(x,b)
 return b
def db(t,env=()):
 if t[0]=='v':return ('var',env.index(t[1]))
 if t[0]=='l':return ('abs',db(t[2],(t[1],)+env))
 return ('app',db(t[1],env),db(t[2],env))
def normal(t,budget=300000):
 for n in range(budget):
  r=next(iter(redexes(t)),None)
  if r is None:return t,n
  t=contract(t,r)
  if node_count(t)>100000:raise RuntimeError('size cap')
 raise RuntimeError('reduction budget')
S=lam(['a','b','c'],apps(V('a'),V('c'),A(V('b'),V('c'))))
K=lam(['a','b'],V('a'))
def pair(a,b):return L('r',apps(V('r'),a,b))
# A variable p keeps its application to the SK basis in normal form.
update=lam(['p','x'],pair(V('p'),apps(V('p'),S,K,V('x'))))
H=lam(['h','old','data','k'],apps(V('k'),V('h'),A(V('data'),update)))
def packet(p,x):return pair(H,pair(p,x))

def free(t):
 if t[0]=='v':return {t[1]}
 if t[0]=='l':return free(t[2])-{t[1]}
 return free(t[1])|free(t[2])
def abstract(v,e):
 if e==V(v):return apps(V('S'),V('K'),V('K'))
 if v not in free(e):return A(V('K'),e)
 assert e[0]=='a'
 return apps(V('S'),abstract(v,e[1]),abstract(v,e[2]))
def cl(t):
 if t[0]=='v':return t
 if t[0]=='a':return A(cl(t[1]),cl(t[2]))
 return abstract(t[1],cl(t[2]))
def alpha_fresh(t):
 counter=[0]
 def walk(term,env):
  if term[0]=='v':return V(env[term[1]])
  if term[0]=='a':return A(walk(term[1],env),walk(term[2],env))
  name='source_'+str(counter[0]);counter[0]+=1
  return L(name,walk(term[2],dict(env,**{term[1]:name})))
 return walk(t,{})
def code(t):return lam(['S','K'],cl(alpha_fresh(t)))

def bit(b):return lam(['n','c'],V('c' if b else 'n'))
def word(bits):
 result=lam(['n','c'],V('n'))
 for b in reversed(bits):result=lam(['n','c'],apps(V('c'),bit(b),result))
 return result
push=L('x',lam(['n','c'],apps(V('c'),bit(False),V('x'))))
flip=L('x',apps(V('x'),word([True]),lam(['b','tail'],word([]))))

Y=L('f',A(L('z',A(V('f'),A(V('z'),V('z')))),L('z',A(V('f'),A(V('z'),V('z'))))))
def cons(head,tail):return lam(['n','c'],apps(V('c'),head,tail))
# Least-significant bit first. A true bit propagates a carry recursively.
carry_case=lam(['b','tail'],apps(V('b'),cons(bit(True),V('tail')),cons(bit(False),A(V('rec'),V('tail')))))
inc=A(Y,lam(['rec','xs'],apps(V('xs'),word([True]),carry_case)))

def binary_bits(n):
 bits=[]
 while n:bits.append(bool(n&1));n>>=1
 return bits

def run():
 reports=[]
 for name,program,state in [('push',push,[]),('toggle_empty_nonempty',flip,[]),('binary_increment_recursive',inc,[])]:
  pc=code(program);current=db(packet(pc,word(state)));previous=current
  assert not list(redexes(db(H)))
  assert not list(redexes(db(pc)))
  for i in range(10):
   expected_state,_=normal(('app',db(program),db(word(state))))
   actual,steps=normal(('app',current,previous))
   # Extract actual current word without interpreting a program.
   payload=actual[1][2][1][2]
   assert payload==expected_state
   assert is_closed(actual) and not list(redexes(actual))
   reports.append(dict(program=name,step=i+1,beta_steps=steps,nodes=node_count(actual)))
   previous,current=current,actual
   if name=='push':state=[False]+state
   elif name=='toggle_empty_nonempty':state=[] if state else [True]
   else:state=binary_bits(i+1)
 return reports
if __name__=='__main__':
 import json
 print(json.dumps(run(),indent=2))
