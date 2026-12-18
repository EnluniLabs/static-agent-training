"""Audit physical action provenance on the opposite-direction tests for wiring 901."""
import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path
from .alignment import Alignment,remap
from .run import REPLAYS,GOALS,grid,read,write_json,RewiredNumberLine
from .package import CalibratedPackage
from static_agent_training.experimental.agent_s_bridge import evaluate


def audit(root,name,side):
    other="left" if side=="right" else "right"
    path=root/"validation"/name/("rewired-"+other)/"901"
    package=CalibratedPackage.restore(root/(name+"-package.json.gz"))
    frame=Alignment.from_data(read(path/"exposure.json.gz"))
    assert frame.reference.tolist()==package.frame.reference.tolist()
    agent=remap(package.source,frame.permutation)
    setup=read(Path("builds/agent-s-plus/build-001/bridging/frozen-specialists/setup.json"))
    assert list(package.source.parent_ids)==[setup["specialists"][k]["frozen_identity"] for k in ("left","right")]
    tasks=grid(GOALS,side)
    tally=Counter()
    for seed in REPLAYS:
        result=evaluate(agent,tasks,seed=seed,trace=True,environment=RewiredNumberLine.create(901))
        tally["wins"]+=result["successes"]
        tally["executed"]+=result["actions"]
        for _,events in groupby(result["trace"],lambda r:r["episode"]):
            taken=0
            for _,batch in groupby(events,lambda r:r["round"]):
                rows=list(batch)
                proposals=[r for r in rows if r["mode"]=="action"]
                end=rows[0]["actions"]
                count=end-taken
                taken=end
                for wire,group in groupby(sorted(proposals,key=lambda r:r["signal"]),lambda r:r["signal"]):
                    banks=[r["bank"] for r in group]
                    n=min(count,len(banks))
                    if n<len(banks) and len(set(banks))>1:
                        tally["ambiguous"]+=n
                    else:
                        for bank in banks[:n]:
                            tally[("left","right")[bank]]+=1
                    count-=n
                assert count==0
    assert tally["left"]+tally["right"]+tally["ambiguous"]==tally["executed"]
    assert tally["wins"]==sum(read(path/"history.json")[9]["rewired"][side+"_wins"])
    return dict(tally,matching_fraction_lower_bound=tally[side]/tally["executed"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    rows={}
    for name in ("activation1","activation2"):
        rows[name]={side:audit(args.root,name,side) for side in ("left","right")}
        print(name,rows[name],flush=True)
    write_json(args.root/"routing.json",rows)
