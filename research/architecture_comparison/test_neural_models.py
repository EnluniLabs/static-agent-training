import unittest,random,math,ctypes
import numpy as np
from .neural_models import *

class IndependentNeuralTests(unittest.TestCase):
 def test_native_reference_lifetime_parity(self):
  for recurrent in [0,1,2]:
   m=NeuralController.initialize(4,recurrent,random.Random(9));before=m.weights.copy()
   for mode in ['off','empirical']:
    a=m.evaluate([(-20,20),(20,-20),(0,3)],213,learning=mode,round_limit=24,trace=True,return_weights=True)
    b=m.evaluate([(-20,20),(20,-20),(0,3)],213,learning=mode,round_limit=24,trace=True,backend='python',return_weights=True)
    for key in ['successes','rounds','actions','tested','correct','trace']:self.assertEqual(a[key],b[key])
    np.testing.assert_allclose(a['weights'],b['weights'],atol=1e-12,rtol=1e-12)
    if mode=='off':np.testing.assert_array_equal(a['weights'],before)
    else:self.assertGreater(np.max(np.abs(np.array(a['weights'])-before)),0)
   np.testing.assert_array_equal(m.weights,before)
 def test_native_gradient_finite_differences(self):
  for recurrent in [0,1,2]:
   m=NeuralController.initialize(3,recurrent,random.Random(3));h=m.hidden;rng=np.random.default_rng(9)
   input=rng.normal(size=(2,25));input[:,0]=1;prior=rng.normal(size=(2,h));target=rng.integers(0,2,size=24).astype(float);mask=[1,0]
   hidden,logits=forward(m,input,prior);v=lambda x:(ctypes.c_double*np.asarray(x).size)(*np.asarray(x).ravel())
   w=v(m.weights);xo=v(input);po=v(prior);ho=v(hidden);lo=v(logits);to=v(target);mi=(ctypes.c_int*2)(*mask)
   library().ac_nn_update(h,recurrent,w,xo,po,ho,lo,to,mi,.05,.005)
   after=np.array(list(w));off=m.offset()
   def loss(weights):
    model=NeuralController(h,recurrent,weights);_,z=forward(model,input,prior)
    return sum(float(np.logaddexp(0,z[0,k])-target[k]*z[0,k]) for k in range(24))
   probes=[0,4,h*25-1,off,off+2,off+23*(h+1),off+24*(h+1),off+33*(h+1)]
   if recurrent==1:probes.extend([h*25,h*25+2])
   if recurrent==2:probes.extend([h*25,2*h*25,3*h*25,3*h*25+h*h,3*h*25+2*h*h,3*h*25+3*h*h-1])
   for index in probes:
    plus=m.weights.copy();minus=m.weights.copy();plus[index]+=1e-5;minus[index]-=1e-5
    grad=(loss(plus)-loss(minus))/2e-5
    rate=.05 if index>=off else .005/24
    self.assertAlmostEqual((after[index]-m.weights[index])/rate,-grad,places=6)
 def test_roundtrip(self):
  m=NeuralController.initialize(5,True,random.Random(8));self.assertEqual(m.to_data(),NeuralController.from_data(m.to_data()).to_data())
