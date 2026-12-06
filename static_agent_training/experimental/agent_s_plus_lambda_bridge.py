"""Coherent native S bridge over two immutable coverings of one S+ structure."""
from .agent_s import AgentS
from .agent_s_plus import AgentSPlus
from .agent_s_bridge import AgentSBridge,evaluate as evaluate_bridge

def materialize(cover):
 data=cover.base.to_data();data.update(embedding=cover.embedding,expectations=cover.expectations)
 return AgentS.from_data(data)

class AgentSPlusLambdaBridge:
 schema='crt-splus-lambda-cover-bridge-v1'
 def __init__(self,covers,bridge):
  if len(covers)!=2 or covers[0].base.to_data()!=covers[1].base.to_data():raise ValueError('Two coverings of one frozen structure required')
  self.covers=tuple(AgentSPlus.from_data(m.to_data()) for m in covers)
  expected=[materialize(m).to_data() for m in self.covers]
  if [m.to_data() for m in bridge.parents]!=expected:raise ValueError('Bridge banks do not match preserved coverings')
  self.bridge=AgentSBridge.from_data(bridge.to_data())
 def to_data(self):return dict(schema_version=self.schema,covers=[m.to_data() for m in self.covers],bridge=self.bridge.to_data())
 @classmethod
 def from_data(cls,data):
  if data.get('schema_version')!=cls.schema:raise ValueError('Wrong bridge schema')
  return cls([AgentSPlus.from_data(x) for x in data['covers']],AgentSBridge.from_data(data['bridge']))
 def evaluate(self,tasks,*,seed=0,environment='original',trace=False):
  return evaluate_bridge(self.bridge,tasks,seed=seed,environment=environment,learning='off',trace=trace)
