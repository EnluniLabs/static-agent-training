import unittest,random
import numpy as np
from .runtime import evaluate,VARIANTS
from research.architecture_comparison.test_neural_graph import NeuralControlTests
from static_agent_training.experimental.agent_z_kernels import NativeKernels

class FeedbackTests(unittest.TestCase):
 def source(self):return NeuralControlTests().source(NativeKernels())
 def test_reference_native_all_modes_slots_and_immutability(self):
  m=self.source();before=m.to_data();tasks=[(-20,20),(20,-20),(0,3),(-2,-2),(4,-7)]
  for variant in VARIANTS:
   for mode in ['off','empirical','structural','both']:
    a=evaluate(m,tasks,313,mode,variant,trace=True,return_weights=True)
    b=evaluate(m,tasks,313,mode,variant,trace=True,return_weights=True,backend='python')
    for k in a:
     if k in ['embedding','continuation']:np.testing.assert_allclose(a[k],b[k],atol=2e-13,rtol=2e-13)
     elif k=='trace':
      self.assertEqual(len(a[k]),len(b[k]))
      for x,y in zip(a[k],b[k]):
       for c in x:
        if c=='compatibility':self.assertAlmostEqual(x[c],y[c],places=12)
        else:self.assertEqual(x[c],y[c])
     else:self.assertEqual(a[k],b[k],k)
    if mode in ('off','empirical'):self.assertEqual(a['embedding'],m.embedding)
    if mode in ('off','structural'):self.assertEqual(a['continuation'],m.continuation)
    self.assertLessEqual(a['max_active'],2 if variant=='original' else 4)
  self.assertEqual(before,m.to_data())
 def test_original_is_production_exactly(self):
  m=self.source();tasks=[(-20,20),(20,-20),(0,3),(4,-7)]
  for mode in ['off','empirical','structural','both']:
   a=evaluate(m,tasks,77,mode,trace=True,return_weights=True)
   b=m.kernels.evaluate(m,tasks,random.Random(77),round_limit=64,empirical_rate=.05 if mode in ('both','empirical') else 0,structural_rate=.05 if mode in ('both','structural') else 0,trace=True,return_weights=True,metrics=True,playback=True)
   for k in ['successes','rounds','actions','tested','correct','successful_actions','embedding','continuation']:self.assertEqual(a[k],b[k],k)
   flat=[e for row in b['trace'] for e in row]
   self.assertEqual(len(a['trace']),len(flat))
   for x,y in zip(a['trace'],flat):
    self.assertEqual(x['pair'],m.index[y['chain']['pair']]);self.assertEqual(x['signal'],int(y['signal'],16))
    self.assertEqual(x['observation'],int(y['observation'],16) if y['observation'] is not None else -1)
 def test_refresh_is_bounded_even_when_all_successors_loop(self):
  m=self.source();m.mode_logits=[[-1000.] for _ in m.ids]
  tasks=[(-20,20)]*2
  a=evaluate(m,tasks,72,'off','extra_persistent',trace=True,round_limit=8)
  b=evaluate(m,tasks,72,'off','feedback_refresh',trace=True,round_limit=8)
  self.assertEqual(a['max_active'],4);self.assertEqual(b['max_active'],4)
  self.assertGreater(b['feedback_activations'],a['feedback_activations'])
  for r in range(1,8):
   old=[e for e in b['trace'] if e['round']==r-1 and e['slot']<2]
   new={e['slot']:e for e in b['trace'] if e['round']==r}
   for e in old:
    if e['successor']>=0:self.assertEqual(new[e['slot']]['pair'],e['successor'])
 def test_empirical_erasure_all_variants(self):
  m=self.source();tasks=[(-20,20),(20,-20),(4,-7)]*5
  for v in VARIANTS:
   a=evaluate(m,tasks,19,'off',v,trace=True);b=evaluate(m,tasks,19,'empirical',v,trace=True)
   for k in ['successes','rounds','actions','tested','feedback_rounds','feedback_activations']:self.assertEqual(a[k],b[k])
   def core(r):return [(e['slot'],e['pair'],e['successor'],e['observation'],e['position'],e['signal'] if e['observation']<0 else None) for e in r['trace']]
   self.assertEqual(core(a),core(b))
 def test_validation(self):
  m=self.source()
  for kw in [dict(variant='unbounded'),dict(learning='reward'),dict(backend='unknown'),dict(round_limit=-1)]:
   with self.assertRaises(ValueError):evaluate(m,[(0,1)],3,**kw)
if __name__=='__main__':unittest.main()
