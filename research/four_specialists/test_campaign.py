import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
from .campaign import *

class CampaignTests(unittest.TestCase):
 def test_domains_are_disjoint_exhaustive_and_heldout_is_separate(self):
  grids=[set(task_grid(d,'full')) for d in DOMAINS]
  self.assertEqual(set.union(*grids),set(task_grid('mixed','full')))
  for i,a in enumerate(grids):
   for b in grids[i+1:]:self.assertFalse(a&b)
  for domain in DOMAINS:
   a=set(task_grid(domain,'training'));b=set(task_grid(domain,'assessment'))
   self.assertFalse(a&b);self.assertEqual(a|b,set(task_grid(domain,'full')))
   self.assertEqual(sample(7,100,domain),sample(7,100,domain))
 def test_specialist_and_four_parent_bridge_smoke_and_resume(self):
  settings=dict(population=4,generations=2,episodes=4)
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);parents=[]
   for i,role in enumerate(DOMAINS):
    result=train_stage(root/role,role,settings,7+i)
    self.assertEqual(result['status'],'completed');parents.append(AgentZPlus.from_data(read_z_artifact(root/role/'selected-candidate.json.gz')))
   old=[p.to_data() for p in parents]
   # Removing only the final export forces deterministic resume from the actual population checkpoint.
   saved=train_stage(root/'bridge','bridge',settings,9,parents);(root/'bridge'/'FINAL.json').unlink()
   replay=train_stage(root/'bridge','bridge',settings,9,parents)
   self.assertEqual(saved['selected_id'],replay['selected_id']);self.assertEqual(saved['scores'],replay['scores'])
   self.assertEqual(old,[p.to_data() for p in parents])
   self.assertEqual(len(read_z_artifact(root/'bridge'/'selected-candidate.json.gz')['parents']),4)
 def test_stop_checkpoint(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'STOP').touch();result=train_stage(root/'left-short','left-short',dict(population=2,generations=2,episodes=2),7,campaign=root)
   self.assertEqual(result['status'],'stopped');self.assertTrue((root/'left-short'/'checkpoint.json.gz').exists())
if __name__=='__main__':unittest.main()
