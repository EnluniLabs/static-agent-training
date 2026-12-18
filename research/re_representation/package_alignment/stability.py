"""Compare endpoint recovery, transient errors and time to a stable mapping."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from static_agent_training.experiment import write_json
from .run import read, RewiredNumberLine, MARKS


def summarize(folder):
    cells = []
    for f in sorted((folder/"validation").glob("*/*/*/history.json")):
        run = f.parent
        name, kind, seed = run.parts[-3:]
        assert (run/"complete.json").exists()
        rows = read(f)
        trace = read(run/"blocks.json")
        assert len(trace) == 402
        tested = "left" if kind == "rewired-right" else "right"
        exp = rows[len(MARKS)-1]
        def settled(phase, target):
            times = [r for r in trace if r["phase"] == phase]
            n = max((i+1 for i, r in enumerate(times) if r["permutation"] != target), default=0)
            return times[n]["end"] if n < len(times) else None
        cells.append(dict(name=name, condition=kind, seed=int(seed),
                          opposite_regained=exp["rewired"][tested] == rows[0]["original"][tested],
                          settled=settled("exposure",list(RewiredNumberLine.create(int(seed)).permutation)),
                          returned=settled("return",list(range(24))),
                          online=sum(t["wins"] for t in trace[:201])/100000))
    assert len(cells)==12
    stats = dict(recovered=sum(c["opposite_regained"] for c in cells),
                 online_mean=sum(c["online"] for c in cells)/len(cells))
    for key in ("settled","returned"):
        reached = [c[key] for c in cells if c[key] is not None]
        stats[key] = dict(count=len(reached), median=median(reached) if reached else None,
                          max=max(reached,default=None), min=min(reached,default=None))
    for side in ("left","right"):
        path = folder/"subsets"/side/"20261204"
        rows = read(path/"history.json")
        stats[side] = dict(minimum=min(r["original"]["mixed"] for r in rows),
                           endpoint=rows[len(MARKS)-1]["original"]["mixed"])
        if (path/"blocks.json").exists():
            stats[side]["changed_blocks"] = sum(
                t["permutation"] != list(range(24)) for t in read(path/"blocks.json"))
    return dict(stats=stats, cells=cells)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("folder",type=Path)
    root=ap.parse_args().folder
    result={}
    for method in ("standard", "fresh", "confirm", "window-3000"):
        report=summarize(root if method=="standard" else root/method)
        print(method,report["stats"])
        result[method]=report
    write_json(root/"stability.json",result)
