"""Rigidly rotated number line: world points (0,y), with no sensory recoding."""
from .agent_z_environment import BalancedNeighborNumberLine

class VerticalLine(BalancedNeighborNumberLine):
 environment='vertical-line'
 @property
 def physical_position(self):return (0,self.position)
 @property
 def physical_goal(self):return (0,self.goal)
 @property
 def action_vectors(self):return {wire:(0,step) for wire,step in self.actions.items()}

def evaluate_bridge(model,tasks,**kwargs):
 """Exact native execution under y↔x isomorphism; not a remapping-learning test."""
 from .agent_s_bridge import evaluate
 if model.width!=24 or not model.balanced_input:raise ValueError('Vertical baseline requires the balanced 24-bit neighbor interface')
 if 'environment' in kwargs:raise ValueError('This adapter fixes the vertical-line environment')
 return evaluate(model,tasks,environment='original',**kwargs)
