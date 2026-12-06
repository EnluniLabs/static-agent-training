import unittest,ctypes as c
from static_agent_training.experimental.agent_s_plus_cover_bridge import library
class RouterTests(unittest.TestCase):
 def test_prefers_lower_loss(self):
  lib=library();loss=(c.c_double*2)(.1,1.)
  self.assertEqual(lib.spr_pick(loss,.05,.1,.5),0)
  self.assertEqual(lib.spr_pick(loss,.05,.1,.99),1)
 def test_only_selected_updates(self):
  lib=library();loss=(c.c_double*2)(.7,.7)
  lib.spr_update(loss,1,.1,24,.5);self.assertAlmostEqual(loss[0],.7);self.assertAlmostEqual(loss[1],.4)
 def test_no_feedback_no_update(self):
  lib=library();loss=(c.c_double*2)(.7,.7)
  lib.spr_update(loss,0,.1,0,.5);self.assertAlmostEqual(loss[0],.7)
