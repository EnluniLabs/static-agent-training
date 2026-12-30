import unittest, random
from selection import competition_plan
from audit import *
class SelectionTests(unittest.TestCase):
    def test_elites_and_diversity(self):
        for n in range(2,130):
            for groups in [1,3,n]:
                order=random.Random(n).sample(range(n),n)
                ids=[j%groups for j in range(n)]
                keep,parents=competition_plan(order,ids)
                self.assertEqual(len(keep),n//2)
                self.assertEqual(len(keep)+len(parents),n)
                self.assertEqual(len(set(keep)),len(keep))
                self.assertTrue(set(parents)<=set(keep))
                self.assertEqual(set(parents),set(order[:max(1,n//4)]))
                self.assertTrue(len(set(ids[j] for j in keep))==groups or len(set(ids[j] for j in keep))>=n//2-max(1,n//4)+1)
    def test_required_singleton_can_breed(self):
        keep,parents=competition_plan(list(range(64)),[0]+[1]*63)
        self.assertEqual(parents.count(0),2)
    def test_old_champion(self):
        m=Model(json.load(gzip.open(probe/'champion.json.gz')))
        h=json.load(open(probe/'history.json'))[-1]
        self.assertEqual(h['generation'],202)
        t=m.run(tasks(202),'s:11:replay:201',quick=False)
        self.assertEqual(t[:,0].sum()/96e6,h['best'])
        self.assertEqual(t[:,12].mean(),h['champion_goal_hits'])
        self.assertEqual(t[:,4].sum(),h['champion_tested_predictions'])
        t=m.run(held,quick=False)
        self.assertEqual(t[:,0].sum()/250e6,h['held_out_frozen'])
        self.assertEqual(t[:,12].mean(),h['frozen_goal_hits'])
if __name__=='__main__':unittest.main()
