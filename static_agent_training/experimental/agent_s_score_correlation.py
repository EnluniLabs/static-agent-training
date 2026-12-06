"""Observational prediction/goal association; never participates in selection."""
import math
from .agent_s_plus_self_score import fitness_components

def pearson(x,y):
 if len(x)!=len(y) or not x:return None
 mx=sum(x)/len(x);my=sum(y)/len(y)
 xx=sum((v-mx)**2 for v in x);yy=sum((v-my)**2 for v in y)
 if xx==0 or yy==0:return None
 return max(-1.,min(1.,sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(xx*yy)))

def ranks(values):
 order=sorted(range(len(values)),key=values.__getitem__);out=[0.]*len(values);i=0
 while i<len(order):
  j=i+1
  while j<len(order) and values[order[j]]==values[order[i]]:j+=1
  for k in range(i,j):out[order[k]]=(i+j-1)/2
  i=j
 return out

def associations(rows):
 x=[r['expectation_score'] for r in rows];y=[r['goal_success'] for r in rows]
 return dict(n=len(rows),pearson=pearson(x,y),spearman=pearson(ranks(x),ranks(y)))

def measurements(scores,models):
 rows=[]
 for i,(s,m) in enumerate(zip(scores,models)):
  c=fitness_components(s,0.)
  rows.append(dict(slot=i,**c,episodes=s['episodes'],successes=s['successes'],tested_expectations=s['tested'],prediction_episodes=s['prediction_episodes'],prediction_nll_sum=s['prediction_nll_sum'],exact_correct_predictions=s['correct'],actions=s['actions'],pairs=len(m.ids),terms=len(m.term_ids)))
 covered=[r for r in rows if r['tested_expectations']>0]
 best_goal=max(rows,key=lambda r:r['goal_success']);best_expectation=max(rows,key=lambda r:r['expectation_score'])
 return rows,dict(all_agents=associations(rows),expectation_emitting_agents=associations(covered),mean_expectation_score=sum(r['expectation_score'] for r in rows)/len(rows),goal_champion=best_goal,expectation_champion=best_expectation)
