import tempfile,unittest
from pathlib import Path
from static_agent_training.workspace_sessions import SessionManager,KINDS
from static_agent_training.agent_families import ACTIVE
class AgentRetirementTests(unittest.TestCase):
 def test_only_retained_agent_sessions_are_selectable(self):
  with tempfile.TemporaryDirectory() as d:
   manager=SessionManager(Path(d))
   for kind in ['agent-q-training','agent-neo-training','agent-d-control-training','agent-bridge-training','training','sensory-training','senses','comparison','model-comparison','starting-population-benchmark']:
    with self.subTest(kind=kind),self.assertRaises(ValueError):manager.command(kind,{},Path(d)/'unused')
  for family in ACTIVE:self.assertIn(family+'-training',KINDS)
 def test_retired_sources_removed(self):
  base=Path(__file__).resolve().parents[1]/'static_agent_training/experimental'
  for name in ['agent_q.py','agent_w.py','agent_d.py','agent_neo.py','agent_y.py','agent_bridge.py']:
   with self.subTest(name=name):self.assertFalse((base/name).exists())
