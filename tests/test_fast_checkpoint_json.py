import gzip,tempfile,unittest
from pathlib import Path
from static_agent_training.experiment import write_json
from static_agent_training import serialization
class FastJSONTests(unittest.TestCase):
 def test_exact_bytes(self):
  with tempfile.TemporaryDirectory() as d:
   a=Path(d)/'a.json.gz';b=Path(d)/'b.json.gz';data={'weights':[[.1,-0.,1e-20]],'terms':('abs',('var',0)),'flags':[True,None,'lambda']};write_json(a,data);write_json(b,data,fast=True);self.assertEqual(gzip.decompress(a.read_bytes()),gzip.decompress(b.read_bytes()))
 def test_deep_and_explicit_fragment(self):
  for fragment in [False,True]:
   value=0
   for _ in range(1500):value=[value]
   if fragment:value={'encoded':serialization.EncodedJSON('[1,2]')}
   with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'x.json.gz';write_json(p,value,fast=True);serialization.loads(gzip.decompress(p.read_bytes()))
 def test_failure_keeps_previous(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.json.gz';write_json(p,{'old':1},fast=True);before=p.read_bytes()
   with self.assertRaises(TypeError):write_json(p,{'bad':object()},fast=True)
   self.assertEqual(p.read_bytes(),before)
