"""Explicit evolutionary objective only; no lifetime parameter updates."""
import math
PROTOCOL='coverage-geomean-likelihood-v1'
def fitness_components(result,weight):
 if not 0<=weight<=1:raise ValueError('Invalid self-score weight')
 episodes=result['episodes'];tested=result['tested'];covered=result['prediction_episodes'];loss=result['prediction_nll_sum']
 if episodes<1 or not 0<=covered<=episodes or tested<0 or loss<0 or not math.isfinite(loss):raise ValueError('Invalid prediction statistics')
 coverage=covered/episodes
 likelihood=math.exp(-loss/(24*tested)) if tested else 0.
 expectation=coverage*likelihood;goal=result['successes']/episodes
 return dict(goal_success=round(goal,12),expectation_score=round(expectation,12),prediction_coverage=round(coverage,12),prediction_likelihood=round(likelihood,12),selection_fitness=round((1-weight)*goal+weight*expectation,12))
