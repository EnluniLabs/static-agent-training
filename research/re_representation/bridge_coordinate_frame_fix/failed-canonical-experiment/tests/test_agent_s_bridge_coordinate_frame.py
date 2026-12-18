import copy,math,unittest
import numpy as np
from tests.test_agent_s_bridge_coactivation import BridgeCoactivationTests
from static_agent_training.experimental.agent_s_plus_learning_bridge import create,evaluate,materialize
from static_agent_training.experimental.agent_s_plus_learning_bridge_gpu import scores

class BridgeCoordinateFrameTests(unittest.TestCase):
 def state(self):
  m=BridgeCoactivationTests().models()[0];s=create(m)
  perm=list(range(24));perm[0],perm[2]=perm[2],perm[0];perm[1],perm[3]=perm[3],perm[1]
  for cover in s['bank_covers']:
   cover['permutation']=perm[:];cover['embedding']=[[row[0]]+[row[j+1] for j in perm] for row in cover['source']['embedding']];cover['expectations']=[[row[j] for j in perm] for row in cover['source']['expectations']]
  return s
 def test_bridge_evidence_uses_canonical_logits_with_nonidentity_bank_cover(self):
  state=self.state();before=copy.deepcopy(state);r=evaluate(state,[(10,-8),(-10,8)]*4,seed=31,round_limit=12,trace=True,bridge_learning=True,specialist_learning=False)
  evidence=np.zeros((24,24));wrong=np.zeros((24,24));decay=2**(-1/10000);model=materialize(state);count=0
  for e in r['trace']:
   if e['bank']<0 or e['observation'] is None:continue
   bank=e['bank'];index=model.parents[bank].output_index[e['result']];canonical=state['bank_covers'][bank]['source']['expectations'][index];mapped=model.parents[bank].expectations[index];obs=int(e['observation'],16);evidence*=decay;wrong*=decay;count+=1
   for i in range(24):
    for j in range(i%2,24,2):
     bit=(obs>>(23-j))&1
     def support(z):return max(0.,math.log(2.)-(max(z,0)-z*bit+math.log1p(math.exp(-abs(z)))))
     evidence[i,j]+=support(canonical[i]);wrong[i,j]+=support(mapped[i])
  self.assertGreater(count,0);self.assertGreater(float(np.max(np.abs(evidence-wrong))),1e-4)
  np.testing.assert_allclose(r['state']['evidence'],evidence,rtol=1e-12,atol=1e-12);self.assertEqual(state,before);self.assertEqual(r['state']['bank_covers'],state['bank_covers'])
 def test_native_gpu_canonical_frame_parity_after_bank_remapping(self):
  state=self.state();tasks=[(10,-8),(-10,8)]*5
  for learn_banks in [False,True]:
   a=evaluate(state,tasks,seed=31,round_limit=12,bridge_learning=True,specialist_learning=learn_banks);b=scores([state],tasks,seed=31,round_limit=12,bridge_learning=True,specialist_learning=learn_banks)[0]
   for k in ['successes','actions','rounds','emitted','cover_updates','bank_cover_updates']:self.assertEqual(a[k],b[k],k)
   self.assertEqual(a['state']['permutation'],b['state']['permutation']);np.testing.assert_allclose(a['state']['evidence'],b['state']['evidence'],atol=1e-12,rtol=1e-12)
   for x,y in zip(a['state']['bank_covers'],b['state']['bank_covers']):self.assertEqual(x['permutation'],y['permutation']);np.testing.assert_allclose(x['evidence'],y['evidence'],atol=1e-12,rtol=1e-12)
 def test_legacy_bridge_evidence_requires_explicit_fresh_cover(self):
  state=self.state();state.pop('bridge_evidence_frame');state['evidence_count']=1
  with self.assertRaisesRegex(ValueError,'Legacy bridge evidence'):evaluate(state,[(0,-3)],bridge_learning=True)
  with self.assertRaisesRegex(ValueError,'Legacy bridge evidence'):scores([state],[(0,-3)],seed=0,bridge_learning=True)
  evaluate(state,[(0,-3)],bridge_learning=False,specialist_learning=False)
