"""Exhaustive finite witnesses, not a general proof assistant."""
from itertools import product

def primitive_violations(physical,internal,encoding):
    errors=[]
    for action,transitions in physical.items():
        for x,y in transitions.items():
            q=encoding[x]
            if action not in internal or q not in internal[action] or internal[action][q]!=encoding[y]:
                errors.append((action,x,y,q))
    return errors

def measurement_violations(observation,encoding,readout):
    return [x for x,value in observation.items() if readout.get(encoding[x])!=value]

def composition_violations(physical,internal,encoding,max_length):
    errors=[]
    for n in range(max_length+1):
        for word in product(physical,repeat=n):
            for start in encoding:
                x=start;q=encoding[start];valid=True
                for a in word:
                    if x not in physical[a]:valid=False;break
                    x=physical[a][x]
                    if a not in internal or q not in internal[a]:
                        errors.append((start,word,'undefined internal step'));valid=False;break
                    q=internal[a][q]
                if valid and encoding[x]!=q:errors.append((start,word,'mismatched composition'))
    return errors
