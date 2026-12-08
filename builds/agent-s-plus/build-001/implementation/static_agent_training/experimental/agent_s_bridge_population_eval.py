"""Whole-population bridge fitness, versioned independent episode sampling."""
PROTOCOL='native-serial-v1'
def scores(models,tasks,*,seed,backend,round_limit=64,chunk_agents=2048,environment="original"):
 tasks=tuple(tasks);seeds=tuple(f'{seed}:episode:{i}' for i in range(len(tasks)));result=[]
 if backend=='gpu':
  from .agent_s_bridge_resident import ResidentBridge
  for start in range(0,len(models),chunk_agents):result.extend(ResidentBridge(models[start:start+chunk_agents],round_limit=round_limit,environment=environment).evaluate_serial_population(tasks,seed=seed)['rows'])
 elif backend=='cpu-batch':
  from .agent_s_bridge import evaluate
  for m in models:
   if getattr(m,'schema','')=='crt-agent-j-bridge-v1':
    from .agent_j_bridge import evaluate as evaluate_j
    result.append(evaluate_j(m,tasks,seed=seed,learning='off',round_limit=round_limit,environment=environment))
   else:result.append(evaluate(m,tasks,seed=seed,learning='off',round_limit=round_limit,environment=environment))
 else:raise ValueError('Unsupported bridge population backend')
 return result
