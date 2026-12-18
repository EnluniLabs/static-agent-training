"""Research-only shared external covering. All interaction and fitting use C++."""
import ctypes as c
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from static_agent_training.experimental import agent_s_bridge_kernels as bridge
from static_agent_training.experimental import agent_s_plus_kernels as single
from static_agent_training.experimental.agent_s_plus import AgentSPlus, validate_permutation
from static_agent_training.experimental.agent_s_plus_merge import materialized_source
from static_agent_training.experimental.agent_s_bridge import AgentSBridge, identity
from static_agent_training.experimental.agent_s_expectation_bridge import AgentSExpectationBridge
from static_agent_training.experimental.agent_s import validate_evaluation

D = 24
SIZE = 1 + D*D + 9*D*4
IDENTITY = tuple(range(D))
NATIVE = Path(single.__file__).resolve().parents[1] / "native"
HEADER = Path(__file__).with_name("profile.hpp")
DPtr = c.POINTER(c.c_double)
IPtr = c.POINTER(c.c_int)


@lru_cache(maxsize=3)
def library(kind):
    if kind not in ("plus", "bridge", "expectation_bridge"):
        raise ValueError("Unknown native S+ package")
    src = NATIVE / f"evaluate_agent_s_{kind}.cpp"
    headers = [NATIVE / f for f in ("evaluate_agent_s.cpp", "evaluate_agent_z.cpp",
               "evaluate_agent_s_plus.cpp", "agent_s_learning.hpp", "agent_s_grid_2d.hpp")]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in [src, HEADER, *headers]))
    cache = Path.home() / ".cache/static-agent-training"
    cache.mkdir(exist_ok=True, parents=True)
    target = cache / f"splus-profile-{digest.hexdigest()[:24]}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp) / target.name
            subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wno-subobject-linkage", "-shared",
                            "-fPIC", "-include", str(HEADER), str(src), "-o", str(out)], check=True)
            out.replace(target)
    lib = c.CDLL(str(target))
    if kind == "plus":
        lib.sp_evaluate.argtypes = single.library().sp_evaluate.argtypes
        lib.sp_prediction_stats.argtypes = single.library().sp_prediction_stats.argtypes
    else:
        lib.sb_evaluate.argtypes = bridge.kernel().argtypes
        if kind == "expectation_bridge":
            lib.seb_setup.argtypes = [c.c_int, IPtr, DPtr, c.c_int, DPtr, DPtr, c.c_double, c.c_int]
            lib.sbc_setup.argtypes = [c.c_int, c.c_int, c.c_double]
    lib.profile_begin.argtypes = []
    lib.calibrate_begin.argtypes = []
    lib.calibrate_end.argtypes = [DPtr]
    lib.profile_end.argtypes = [DPtr]
    lib.profile_fit.argtypes = [DPtr, DPtr, IPtr, c.c_int]
    lib.profile_fit.restype = c.c_double
    lib.profile_advantage.argtypes = [DPtr,DPtr,IPtr,IPtr,c.c_int]
    lib.profile_advantage.restype = c.c_double
    lib.profile_subset.argtypes = [DPtr,DPtr,DPtr,IPtr,c.c_int,DPtr]
    lib.profile_subset.restype = c.c_int
    lib.profile_compatible.argtypes = [DPtr, DPtr, IPtr]
    lib.profile_compatible.restype = c.c_int
    return lib


def package_kind(model):
    if isinstance(model, AgentSExpectationBridge):
        return "expectation_bridge"
    if isinstance(model, AgentSBridge):
        return "bridge"
    if isinstance(model, AgentSPlus):
        return "plus"
    raise TypeError("Expected S+ or a supported package")


def remap(source, permutation):
    """Compose a single sensor permutation with each *grounded* local frame."""
    p = validate_permutation(permutation, D, 2)

    def rows(d):
        d["embedding"] = [[r[0]] + [r[i+1] for i in p] for r in d["embedding"]]
        if "expectations" in d:
            d["expectations"] = [[r[i] for i in p] for r in d["expectations"]]

    if isinstance(source, AgentSPlus):
        from static_agent_training.experimental.agent_s import AgentS
        data = materialized_source(source).to_data()
        rows(data)
        return AgentSPlus(AgentS.from_data(data))
    data = source.to_data()
    rows(data["controller"])
    if "expectation_logits" in data:
        data["expectation_logits"] = [[r[i] for i in p] for r in data["expectation_logits"]]
    for bank in data["parents"]:
        rows(bank)
    from static_agent_training.experimental.agent_s import AgentS
    data["parent_ids"] = [identity(AgentS.from_data(d)) for d in data["parents"]]
    return type(source).from_data(data)


def interact(model, tasks, seed, environment=None, *, calibrate=False):
    """Frozen within a block. Only this harness knows the environment permutation."""
    kind = package_kind(model)
    if model.width != D or not model.balanced_input or model.regions not in (1,2):
        raise ValueError("Use the 24-bit one/two-region interface")
    if kind != "plus" and any(bank.regions != 2 for bank in model.parents):
        raise ValueError("The experiment requires two-region specialists")
    tasks = validate_evaluation(model.base if kind=="plus" else model.core, tasks, "off", 0, 64)
    external = IDENTITY if environment is None else validate_permutation(environment.permutation, D, 2)
    lib = library(kind)
    lib.profile_begin()
    if calibrate:
        lib.calibrate_begin()
    opts = dict(seed=seed, round_limit=64, learning="off", trace=False, rate=0., native_library=lib)
    if kind == "plus":
        result = single.evaluate_native(model, tasks, environment_permutation=external, **opts)
    else:
        if kind == "expectation_bridge":
            # Frozen, materialized expectation bridge. Keep the C buffers alive for the call.
            p = (c.c_int*D)(*IDENTITY)
            e = (c.c_double*(D*D))()
            inputs = bridge.flat(model.embedding)
            outputs = bridge.flat(model.core.expectations)
            lib.seb_setup(D, p, e, 0, inputs, outputs, 10000., 0)
            lib.sbc_setup(len(model.parents), -1, 10000.)
        result = bridge.evaluate_native(model, tasks, observation_map=external, **opts)
    stats = (c.c_double*SIZE)()
    lib.profile_end(stats)
    profile = np.array(stats)
    if profile[0] != len(tasks):
        raise AssertionError("Missing initial observations")
    if calibrate:
        conditional = (c.c_double*(D*SIZE))()
        lib.calibrate_end(conditional)
        result["conditional_profiles"] = np.array(conditional).reshape(D,SIZE)
    return result, profile


def fit(reference, recent, incumbent=IDENTITY, *, motors=True):
    """No action semantics, paired data, source model, or world labels enter this fit."""
    p = (c.c_int*D)(*validate_permutation(incumbent, D, 2))
    def vector(x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (SIZE,) or not np.isfinite(x).all() or x[0] <= 0 or (x<0).any():
            raise ValueError("Invalid sensor profile")
        return (c.c_double*SIZE)(*x)
    cost = library("bridge").profile_fit(vector(reference), vector(recent), p, int(motors))
    return tuple(validate_permutation(p, D, 2)), cost


class Alignment:
    """A single mutable external frame, independent of any local S+ coordinates."""
    def __init__(self, reference, *, motors=True, half_life=1000, checked=False, conditional=None, protect=False, confirm=False, window=0):
        self.reference = np.array(reference, dtype=float)
        self.motors = bool(motors)
        self.checked = bool(checked)
        self.window = int(window)
        if self.window < 0 or self.window != window:
            raise ValueError("Window must be a nonnegative number of episodes")
        self.blocks = []
        self.protect = bool(protect)
        self.confirm = bool(confirm)
        if self.confirm and (self.protect or not self.checked):
            raise ValueError("Use one confirmation rule with the checked fit")
        if self.protect and not self.checked:
            raise ValueError("Protect requires compatibility checking")
        self.kept = 0
        self.rejected = 0
        self.subset = None
        self.conditional = None
        if conditional is not None:
            if not self.checked:
                raise ValueError("Subset fitting requires the compatibility check")
            v = np.array(conditional, dtype=np.float64, order="C")
            if (v.shape!=(D,SIZE) or not np.isfinite(v).all() or
                    (v<0).any() or (v>self.reference).any()):
                raise ValueError("Invalid calibration counts")
            self.conditional = v
        if not 0 < half_life < float("inf") or self.reference.shape != (SIZE,) or self.reference[0] <= 0:
            raise ValueError("Invalid profile or half life")
        self.half_life = half_life
        self.recent = self.reference * (half_life / self.reference[0])
        self.permutation = IDENTITY
        self.cost = 0.

    def observe(self, block):
        if block.shape != (SIZE,) or block[0] <= 0:
            raise ValueError("Empty profile")
        previous, context = self.permutation, self.subset
        if self.window:
            # A bounded record of whole blocks. Never reset it on a world change.
            self.blocks.append(np.array(block, dtype=float, copy=True))
            n = sum(b[0] for b in self.blocks)
            while n - self.blocks[0][0] >= self.window:
                n -= self.blocks.pop(0)[0]
            recent = np.sum(self.blocks,axis=0)
            if n < self.window:
                self.recent = recent
                return
        else:
            recent = self.recent * 2**(-block[0] / self.half_life) + block
        proposal, self.cost = fit(self.reference, recent, self.permutation, motors=self.motors)
        if self.checked and not library("bridge").profile_compatible(
                self.reference.ctypes.data_as(DPtr), recent.ctypes.data_as(DPtr), (c.c_int*D)(*proposal)):
            winner = -1
            if self.conditional is not None:
                p = (c.c_int*D)(*self.permutation)
                cost = c.c_double()
                winner = library("bridge").profile_subset(
                    self.reference.ctypes.data_as(DPtr), self.conditional.ctypes.data_as(DPtr),
                    recent.ctypes.data_as(DPtr), p, int(self.motors), c.byref(cost))
                if winner >= 0:
                    self.permutation = tuple(validate_permutation(p, D, 2))
                    self.subset = (winner//2,winner%2)
                    self.cost = cost.value
            if winner < 0:
                self.rejected += 1
        else:
            self.subset = None
            self.permutation = proposal
        if (self.protect or self.confirm) and previous != self.permutation:
            # A mixture of stale and current observations may suggest changing
            # coordinates even when the latest unblended block needs no change.
            ref = self.reference
            if self.subset is not None:
                k, v = self.subset
                ref = self.conditional[k] if v else self.reference - self.conditional[k]
            args = (ref.ctypes.data_as(DPtr),
                    np.ascontiguousarray(block,dtype=float).ctypes.data_as(DPtr),
                    (c.c_int*D)(*previous))
            veto = (library("bridge").profile_compatible(*args) if self.protect else
                    library("bridge").profile_advantage(
                        *args,(c.c_int*D)(*self.permutation),int(self.motors)) <= 1e-12)
            if veto:
                self.permutation, self.subset = previous, context
                self.kept += 1
        self.recent = recent

    def to_data(self):
        data = dict(schema="splus-empirical-frame-v1", reference=self.reference.tolist(),
                    recent=self.recent.tolist(), permutation=list(self.permutation),
                    cost=self.cost, motors=self.motors, half_life=self.half_life,
                    checked=self.checked, rejected=self.rejected, subset=self.subset,
                    conditional=self.conditional.tolist() if self.conditional is not None else None)

        if self.window:
            data.update(window=self.window, blocks=[b.tolist() for b in self.blocks])
        if self.protect:
            data.update(protect=True, kept=self.kept)
        if self.confirm:
            data.update(confirm=True, kept=self.kept)
        return data

    @classmethod
    def from_data(cls, data):
        if data["schema"] != "splus-empirical-frame-v1":
            raise ValueError("Expected empirical frame")
        frame = cls(data["reference"], motors=data["motors"], half_life=data["half_life"],
                    checked=data.get("checked", False),conditional=data.get("conditional"),
                    protect=data.get("protect",False),confirm=data.get("confirm",False),window=data.get("window",0))
        frame.blocks = [np.array(b,dtype=float) for b in data.get("blocks",[])]
        frame.kept = data.get("kept", 0)
        frame.subset = tuple(data["subset"]) if data.get("subset") is not None else None
        frame.rejected = data.get("rejected", 0)
        frame.recent = np.array(data["recent"], dtype=float)
        frame.permutation = tuple(validate_permutation(data["permutation"], D, 2))
        frame.cost = data["cost"]
        for profile in (frame.reference, frame.recent, *frame.blocks):
            if profile.shape != (SIZE,) or profile[0] <= 0 or not np.isfinite(profile).all() or (profile<0).any():
                raise ValueError("Invalid frame")
        return frame
