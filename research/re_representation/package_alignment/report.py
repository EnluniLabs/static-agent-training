"""Assemble audit-ready tables and the two principal transfer curves."""
from pathlib import Path
import argparse
import csv
from statistics import mean

from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experiment import write_json
from .run import read, MARKS
from .stress import MIRROR


def compile_results(folder):
    records=[]
    for p in sorted((folder/"validation").glob("*/*/*/history.json")):
        name,kind,seed=p.parts[-4:-1]
        side=kind.split("-")[-1]
        other="right" if side=="left" else "left"
        h=read(p)
        assert len(h)==2*len(MARKS) and p.with_name("complete.json").exists()
        baseline=h[0]["original"]
        exposed=h[len(MARKS)-1]
        mapping=list(RewiredNumberLine.create(int(seed)).permutation)
        blocks=read(p.with_name("blocks.json"))
        assert len(blocks)==402
        def settled(phase, permutation):
            rows=[r for r in blocks if r["phase"]==phase]
            last=max((i for i,r in enumerate(rows) if r["permutation"]!=permutation),default=-1)
            return rows[last+1]["end"] if last+1<len(rows) else None
        records.append(dict(package=name,seed=int(seed),exposed=side,tested=other,
            baseline=baseline[other],before=h[0]["rewired"][other],after=exposed["rewired"][other],
            mixed_before=baseline["mixed"],mixed_rewired=exposed["rewired"]["mixed"],
            original_retention=exposed["original"]["mixed"],return_mixed=h[-1]["original"]["mixed"],
            exposure_settled=settled("exposure",mapping),return_settled=settled("return",list(range(24))),
            exact_exposure=exposed["permutation"]==mapping,
            exact_return=h[-1]["permutation"]==list(range(24)),
            online_exposure=sum(r["wins"] for r in blocks[:201])/100000))
    assert len(records)==12
    with (folder/"opposite-direction.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    results={}
    for name in ("activation1","activation2","expectation1","expectation2","direct"):
        comparison={}
        for arm in ("local-covers","checked"):
            d=read(folder/name/"20261204"/arm/"summary.json")
            comparison[arm]=dict(base=d["baseline"]["original"]["mixed"],
                start=d["baseline"]["rewired"]["mixed"], adapted=d["exposure"]["rewired"]["mixed"],
                immediate_retention=d["exposure"]["original"]["mixed"], recovery=d["final"]["original"]["mixed"],
                online_exposure=d["exposure"]["online"], online_return=d["final"]["online"])
        results[name]=comparison
    flips={}
    for arm in ("joint","sensors-only"):
        tally=dict(correct=0,reflected=0,other=0)
        for seed in (20261204,20261212,20261213,20261214):
            d=folder/"activation2"/str(seed)/arm
            p=read(d/"config.json")["encoding"]["permutation"]
            for r in read(d/"blocks.json"):
                if r["end"]<5000:continue
                goal=p if r["phase"]=="exposure" else list(range(24))
                key="correct" if r["permutation"]==goal else ("reflected" if
                    r["permutation"]==[MIRROR[i] for i in goal] else "other")
                tally[key]+=1
        flips[arm]=tally
    write_json(folder/"results.json",dict(comparison=results,opposite=records,orientation=flips))
    print(flips)
    for name in ("activation1","activation2"):
        for side in ("left","right"):
            rows=[r for r in records if r["package"]==name and r["tested"]==side]
            print(name,side,*(round(mean(r[key] for r in rows)*100,2) for key in
                    ("before","after","original_retention","online_exposure")),
                  [r["exposure_settled"] for r in rows],[r["return_settled"] for r in rows])
    return records


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter
    fig, axes=plt.subplots(1,2,figsize=(12,5.7))
    fig.subplots_adjust(left=.076,right=.978,top=.73,bottom=.23,wspace=.18)
    ink="#172c43"
    teal="#007975"
    amber="#b24c0a"
    fig.patch.set_facecolor("#fcfcf9")
    fig.text(.05,.91,"Does adaptation transfer to the opposite direction?",fontsize=20,
             fontweight="bold",color=ink)
    fig.text(.05,.84,"All adaptation goals started on one side. Each curve tests the other side on the new sensor wiring.",
             fontsize=11,color=ink)
    for ax,name in zip(axes,("activation1","activation2")):
        ax.set_facecolor("#fcfcf9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=ink,pad=7)
        ax.grid(axis="y",color="#dfe4e7")
        ax.set_title(("One" if name=="activation1" else "Two")+" bridge slot"+("s" if name=="activation2" else ""),
                     color=ink,fontweight="bold",loc="left",fontsize=13,pad=10)
        for side,color in (("left",teal),("right",amber)):
            other="right" if side=="left" else "left"
            series=[]
            for seed in (901,902,903):
                path=folder/"validation"/name/("rewired-"+side)/str(seed)
                h=read(path/"history.json")[:len(MARKS)]
                series.append([r["rewired"][other] for r in h])
            a=np.array(series)*100
            x=np.arange(len(MARKS))
            ax.fill_between(x,a.min(0),a.max(0),alpha=.13,color=color,lw=0)
            ax.plot(x,a.mean(0),"-o",color=color,lw=2.2,markersize=4,
                    label=f"{side.capitalize()} exposure, {other} test")
            ax.text(9.25,a.mean(0)[-1],f"{a.mean(0)[-1]:.1f}%",color=color,va="center",fontsize=10)
        ax.set_xlim(-.1,10.55)
        ax.set_ylim(0,100)
        ax.set_xticks(range(10),["0","100","500","1k","3k","5k","10k","20k","50k","100k"],fontsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_xlabel("Adaptation episodes",labelpad=9,color=ink)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.055,.055),
               frameon=False,ncol=2,fontsize=10)
    fig.text(.065,.035,"Lines show means and bands show ranges over three wirings. Checkpoints are equally spaced. Each test uses 4,100 frozen episodes.",
             fontsize=9,color="#42566b")
    fig.savefig(folder/"opposite-direction.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    root=ap.parse_args().folder
    compile_results(root)
    plot(root)
