"""Compare the Rust implementation with the public Ajian Motion v6.4.0 tree."""
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

root = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]).resolve()
revision = "73f579e6e436990937cc557ed9128f97de1f97cf"
if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != revision:
    raise SystemExit("Expected Ajian Motion v6.4.0 at " + revision)
sys.path.insert(0, str(source))
from movement import check, conversational_hands as hands, gesture_pose, stride
from movement.stride import inference, weights

exe = Path(os.environ.get("CARGO_TARGET_DIR", root / "target")) / "debug/examples/parity64"
if os.name == "nt":
    exe = exe.with_suffix(".exe")


def rust(mode, **kw):
    data = json.dumps(dict(mode=mode, duration=kw.pop("duration", 2.0), **kw))
    return json.loads(subprocess.check_output([exe], input=data, text=True))


def difference(actual, expected):
    a, b = map(np.array, (actual, expected))
    assert a.shape == b.shape
    if a.ndim == 2 and a.shape[1] == 207:
        x = a[:, 3:].reshape(len(a), 51, 4)
        y = b[:, 3:].reshape(len(b), 51, 4)
        x[(x*y).sum(-1) < 0] *= -1
    d = abs(a-b)
    assert np.isfinite(d).all()
    return float(d.max())


def gait(kind, speed, turn=0, duration=1.5, seed=244):
    ref = stride.generate(kind, speed, duration, turn=turn, seed=seed)
    out = rust("stride", kind=kind, speed=speed, duration=duration, turn=turn, seed=seed)
    d = difference(out["poses"], ref["poses"])
    print(kind, turn, seed, len(ref["poses"]), d, flush=True)
    return d


def model():
    rng = np.random.default_rng(137)
    ctx, style = rng.normal(size=(1, 5, 21)), rng.normal(size=(1, 12))
    out = rust("model", context=ctx[0].tolist(), style=style[0].tolist())
    ref = inference.numpy_forward(ctx, style, weights.group("predict")).ravel()
    return difference(out, ref)


def compare(a, b):
    if isinstance(b, dict):
        return max((compare(a[k], v) for k,v in b.items()), default=0.)
    if isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        return max((compare(x,y) for x,y in zip(a,b)), default=0.)
    if isinstance(b, (int, float)):
        return abs(a-b)
    assert a == b, (a,b)
    return 0.


def overlay(cues, reserved=(), poses=None):
    events = [dict(kind="gesture", **c) for c in cues]
    events.extend(dict(kind="arm", side=s, at=a, duration=b-a) for s,a,b in reserved)
    if poses is None:
        poses = [[0.,.91,0.]+[0.,0.,0.,1.]*51 for _ in range(121)]
    track = dict(duration=2., poses=poses)
    out = rust("hands", cues=cues, reserved=reserved, **track)
    ref = gesture_pose.overlay(track, events)
    d = difference(out["poses"], ref["poses"])
    metrics = check.measure(track)
    m = compare(out["metrics"], metrics)
    assert check.report("test", metrics) == out["report"]
    delta = 0.
    decisions = hands.plan(cues, reserved=reserved)
    assert len(out["decisions"]) == len(decisions)
    for i,p in enumerate(decisions):
        q = out["decisions"][i]
        delta = max(delta, compare(q, {k:v for k,v in p.items() if k != "hands"}))
        for j in range(len(poses)):
            samples = hands.sample(p, 2*j/(len(poses)-1))
            delta = max(delta, compare(out["samples"][i][j], [samples.get(s) for s in hands.SIDES]))
    return m, delta, d


def route(levels, turns=(), lead="right", sharpness=0.66, seed=244):
    recipe = dict(levels=levels, turns=list(turns), lead=lead, sharpness=sharpness, seed=seed)
    ref = stride.route(recipe)
    out = rust("route", **recipe)
    d = difference(out["poses"], ref["poses"])
    print("route", levels, lead, len(ref["poses"]), d, flush=True)
    return d


def main():
    if not __debug__:
        raise SystemExit("Run without -O so checks stay enabled")
    network = model()
    print("model", network, flush=True)
    assert network < 1e-10
    motions = [gait(*args) for args in [
        ("walk", 1.18), ("run", 3.42), ("sprint", 5.48),
        ("walk", 1.32, 70), ("run", 3.25, -60),
        ("sprint", 5.4, 70, 3.4, 72), ("walk", 0.85, 150, 4.1, 0),
        ("run", 3.6, 120, 3.4, 4294967295),
    ]]
    turns = [[0., 0.], [0.5, 15.], [1., 55.]]
    routes = [
        route([[1.2, 0.5], [3.2, 0.7]], sharpness=0.35, seed=17),
        route([[1.2, 0.5], [3.2, 0.7]]),
        route([[0, 0.35], [1.2, 1], [0, 0.5]], lead="left"),
        route([[0, 0.4], [3.4, 1], [0, 0.6]]),
        route([[1.2, 0.5], [3.2, 0.7], [5.3, 0.6]]),
        route([[3.1, 0.6], [0, 0.25], [3.6, 0.6]], turns),
        route([[0, 0.32], [3, 1.2], [0, 0.23], [3.6, 1.1], [0, 0.4]], turns),
        route([[1.1, 0], [2.9, 0], [1.25, 0.3]], turns),
        route([[0, 0], [5.5, 1], [0, 0]], turns),
    ]
    results = []
    for form in hands.FORMS:
        cue = dict(form=form, at=0.13, duration=0.86, emphasis=0.92,
                   visibility="visible", locus="left")
        results.append(overlay([cue]))
    beat = dict(form="beat", at=0.17, duration=0.86, emphasis=1.)
    results.append(overlay([dict(form="hold", at=0.94, duration=0.9), beat]))
    results.append(overlay([beat], [("right", 0., 1.)]))
    results.append(overlay([dict(at=0.12, duration=0.96, referent="Key", feature="size"),
                            dict(at=1.1, duration=0.86, referent=" KEY ", feature="SIZE")]))
    for kind in ["walk", "run", "sprint"]:
        body = stride.generate(kind, seconds=2)["poses"]
        results.append(overlay([beat] if kind == "walk" else [], poses=body))
    spikes = np.array([[0., 0.91, 0.] + [0., 0., 0., 1.] * 51 for _ in range(121)])
    spikes[40, 0] = 0.28
    spikes[63, 1] = 0.51
    spikes[92, 39:43] = [1., 0., 0., 0.]
    results.append(overlay([], poses=spikes.tolist()))
    metrics, samples, poses = map(max, zip(*results))
    maximum = max(network, *motions, *routes, metrics, samples, poses)
    print(f"checker={metrics} samples={samples} overlay={poses} maximum={maximum}")
    assert maximum <= 1e-6 and metrics == 0 and samples < 1e-12
    print(f"PASS {1+len(motions)+len(routes)+len(results)} cases, "
          f"1 network, {len(motions)} gaits, {len(routes)} routes, "
          f"{len(results)} checker and overlay cases")


if __name__ == "__main__":
    main()
