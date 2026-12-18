"""Save and use a calibrated S+ covering without changing the source checkpoint."""
import argparse
from pathlib import Path
import random

from .alignment import Alignment, interact, remap
from .run import TASKS, SOURCES, load, materialize, sha
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_expectation_bridge import AgentSExpectationBridge
from static_agent_training.experiment import write_json
from static_agent_training.experimental.agent_z_experiment import read_z_artifact

TYPES = {cls.schema: cls for cls in (AgentSBridge, AgentSExpectationBridge, AgentSPlus)}


class CalibratedPackage:
    """One shared covering relative to immutable, materialized S+ mappings.

    Calls take explicit seeds just as in the native assessment API. Keep the
    same block schedule to reproduce an interrupted sequence.
    """
    schema = "crt-splus-calibrated-package-v1"

    def __init__(self, source, learner, provenance):
        self.source = source
        self.frame = learner
        self.provenance = provenance
        self.active = remap(self.source, learner.permutation)

    @classmethod
    def ground(cls, model, tasks, seed, *, subsets=False, provenance=None):
        result, ref = interact(model, tasks, seed, calibrate=subsets)
        frame = Alignment(ref, checked=True, conditional=result.get("conditional_profiles"))
        return cls(model, frame, dict(provenance or {}, calibration_episodes=int(ref[0]),
                                      calibration_seed=seed))

    def block(self, tasks, seed, environment=None, *, learning=True):
        """Advance one block. Environment acts only inside the native evaluator."""
        result, observed = interact(self.active,tasks,seed,environment)
        result.pop("state",None)
        if learning:
            old = self.frame.permutation
            self.frame.observe(observed)
            if old != self.frame.permutation:
                self.active = remap(self.source,self.frame.permutation)
        return result

    def to_data(self):
        return dict(schema=self.schema,source=self.source.to_data(),frame=self.frame.to_data(),
                    provenance=self.provenance)

    def save(self,path):
        if Path(path).exists():
            raise FileExistsError(path)
        write_json(path,self.to_data())

    @classmethod
    def restore(cls,path):
        data = read_z_artifact(Path(path))
        if data["schema"] != cls.schema:
            raise ValueError("Expected calibrated S+ package")
        raw = data["source"]
        source = TYPES[raw["schema_version"]].from_data(raw)
        return cls(source,Alignment.from_data(data["frame"]),data["provenance"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--package",choices=tuple(SOURCES),default="activation1")
    ap.add_argument("--seed",type=int,default=901)
    ap.add_argument("--subsets",action="store_true")
    args = ap.parse_args()
    path = Path(SOURCES[args.package])
    package = CalibratedPackage.ground(materialize(*load(path)),
        random.Random(f"stress:ref:{args.seed}").choices(TASKS,k=10000),
        f"stress:ref-replay:{args.seed}",subsets=args.subsets,
        provenance=dict(source=str(path),sha256=sha(path),task_seed=f"stress:ref:{args.seed}"))
    package.save(args.output)
    restored = CalibratedPackage.restore(args.output)
    if restored.to_data() != package.to_data():
        raise AssertionError("Calibrated package did not round trip")
    print("Saved",args.output)
