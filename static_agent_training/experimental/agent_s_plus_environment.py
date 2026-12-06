"""Fixed external sensor recoding; number-line physics and motors are unchanged."""
from dataclasses import dataclass
import hashlib,json,random
from .agent_s_plus import represent,validate_permutation
from .agent_z_environment import BalancedNeighborNumberLine

DEFAULT_RECODING_SEED=20261204

@dataclass(frozen=True)
class RewiredNumberLine:
 permutation:tuple
 encoding_seed:int=DEFAULT_RECODING_SEED
 width:int=24
 regions:int=2
 schema='crt-splus-rewired-number-line-v1'
 def __post_init__(self):
  if self.width!=24 or self.regions!=2:raise ValueError('Rewired environment uses the existing balanced 24-bit, two-region sensor')
  if type(self.encoding_seed)is not int:raise ValueError('Integer encoding seed required')
  object.__setattr__(self,'permutation',tuple(validate_permutation(self.permutation,self.width,self.regions)))
 @classmethod
 def create(cls,seed=DEFAULT_RECODING_SEED):
  rng=random.Random(seed);mapping=list(range(24))
  for region in range(2):
   columns=list(range(region,24,2));shuffled=columns[:]
   while True:
    rng.shuffle(shuffled)
    if all(i!=j for i,j in zip(columns,shuffled)):break
   for j,i in zip(columns,shuffled):mapping[j]=i
  return cls(tuple(mapping),encoding_seed=seed)
 def encode(self,signal):
  if not isinstance(signal,bytes) or len(signal)!=3:raise ValueError('Expected a 24-bit sensor observation')
  return represent(int.from_bytes(signal,'big'),self.permutation,24).to_bytes(3,'big')
 def to_data(self):return dict(schema_version=self.schema,name='rewired-number-line',encoding_seed=self.encoding_seed,width=self.width,regions=self.regions,permutation=list(self.permutation),physics='original bounded -20..20 number line',sensor='balanced position/displacement/four neighbors',action_limit=12,action_policy='batch',action_encoding_seed=0)
 @classmethod
 def from_data(cls,data):
  if data.get('schema_version')!=cls.schema:raise ValueError('Expected rewired number-line environment')
  expected=cls(tuple(data['permutation']),data['encoding_seed'],data['width'],data['regions'])
  if expected.to_data()!=data:raise ValueError('Environment metadata does not match its fixed physical interface')
  return expected
 @property
 def fingerprint(self):return hashlib.sha256(json.dumps(self.to_data(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 def world(self):return RewiredNumberLineWorld(self)

class RewiredNumberLineWorld(BalancedNeighborNumberLine):
 """External adapter used for inspection/tests; native execution uses the same map."""
 def __init__(self,spec):self.spec=spec;super().__init__()
 def measurement(self):return self.spec.encode(super().measurement())
