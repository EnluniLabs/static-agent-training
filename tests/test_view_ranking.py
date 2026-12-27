import unittest
from pathlib import Path
import numpy as np
from static_agent_training.experimental.oriented_light_grid import measurements,task_split,eligible_tasks,transition
from static_agent_training.experimental.view_race import view_race


class ViewRankingTests(unittest.TestCase):
    def test_blind_search_has_no_expected_advantage(self):
        goals=task_split(11)['training']
        tasks=eligible_tasks(tuple(goals))
        views=measurements()
        paths=np.full((1,len(tasks),12),-1,dtype=np.int32)
        for i,(s,g) in enumerate(tasks):
            for j,a in enumerate([1,1,1,2,5,5,1,1,8,1,3,0]):
                s=transition(s,a)
                paths[0,i,j]=s*10000+a
                if views[s]==views[g]:
                    break
        ranking=view_race(tasks,paths,goals)
        self.assertGreater(ranking.max(),0)
        self.assertLess(ranking.min(),0)
        self.assertAlmostEqual(ranking.mean(),0.,places=12)

    def test_target_first_beats_decoy_first(self):
        goals=task_split(11)['training']
        tasks=eligible_tasks(tuple(goals))
        views=measurements()
        s,g=tasks[0]
        other=next(t for x,t in tasks if x==s and views[t]!=views[g])
        paths=np.array([[[p*10000 for p in row]] for row in ((g,-1),(other,g),(other,other),(-1,-1))])
        a,b,c,d=view_race([(s,g)],paths,goals).ravel()
        self.assertGreater(a,b)
        self.assertGreater(b,c)
        self.assertLess(c,0)
        self.assertEqual(d,0)


if __name__=='__main__':
    unittest.main()
