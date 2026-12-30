import random
import unittest
import numpy as np
from static_agent_training.experimental.maxwell_selection import (
    adapt_offspring,competition_plan,unique_first,
)

class MaxwellSelectionTest(unittest.TestCase):
    def test_diverse_parent_plan(self):
        for size in range(2,130):
            order=random.Random(size).sample(range(size),size)
            for groups in (1,3,size):
                ids=[j%groups for j in range(size)]
                keep,parents=competition_plan(order,ids)
                self.assertEqual(len(keep),size//2)
                self.assertEqual(len(keep)+len(parents),size)
                self.assertEqual(len(set(keep)),len(keep))
                self.assertTrue(set(parents)<=set(keep))
                self.assertEqual(set(parents),set(order[:max(1,size//4)]))
    def test_singleton_can_breed(self):
        keep,parents=competition_plan(list(range(64)),[0]+[1]*63)
        self.assertEqual(parents.count(0),2)
    def test_adaptation_changes_reproduction(self):
        order=list(range(64))
        order[:8]=reversed(order[:8])
        _,parents=competition_plan(order,list(range(64)))
        out=adapt_offspring(parents,order,8)
        self.assertEqual(len(out),32)
        self.assertEqual([out.count(i) for i in range(8)],[1]*4+[3]*4)
    def test_duplicates(self):
        rank,n=unique_first([1,0,2,3],np.array([[5,0],[5,0],[5,1],[2,0]]))
        self.assertEqual(n,3)
        self.assertEqual(rank,[1,2,3,0])
