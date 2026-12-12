#!/usr/bin/env python3
"""Headless IPC-GraspSim demo (replication helper, not part of upstream).

For each requested grasp index of an object from dexgrasp_data/phys_grasps_json:
  1. runs the upstream pipeline tools/grasping/phys_grasp_ipc.py (pose noise as in the
     paper, writes the IPC scene file and calls batch.py -> build/IPC_bin offline),
  2. evaluates the final simulated state with the upstream success test of
     compare_ipc_phys.check_collision (object within 1e-2 of both pads, pads not within 1e-2
     of each other), applied to the 5-component output (object, pad, backing, pad, backing;
     the upstream function still asserts 3 components and indexes [2]/[4]), plus a lift check
     (the scripted grasp closes the pads, then lifts them: the object must follow, >= 50 %),
  3. compares with the physical YuMi outcome stored in the JSON (5 trials / grasp).
Prints one line per grasp and `[demo] RESULT: PASS|FAIL`.
PASS = every simulation finished and produced a final-state mesh that could be evaluated
(the IPC vs physical agreement is reported, not required).
"""
import argparse, glob, json, os, re, runpy, subprocess, sys, time

ROOT = "/IPC_sim"
sys.path.insert(0, os.path.join(ROOT, "tools/grasping"))

ap = argparse.ArgumentParser()
ap.add_argument("--obj", default=os.environ.get("DEMO_OBJ", "cube_3cm"))
ap.add_argument("--grasps", default=os.environ.get("DEMO_GRASPS", "0,2,3,5,6,8,19,22"))
ap.add_argument("--trials", type=int, default=int(os.environ.get("DEMO_TRIALS", "1")))
ap.add_argument("--seed", type=int, default=int(os.environ.get("DEMO_SEED", "0")))
ap.add_argument("--timeout", type=int, default=int(os.environ.get("DEMO_TIMEOUT", "1800")))
ap.add_argument("--extra", default=os.environ.get("DEMO_EXTRA", ""), help="extra args for phys_grasp_ipc.py, e.g. '--sharp --time 2'")
a = ap.parse_args()

os.chdir(ROOT)
import trimesh


def mind(a, b):
    c = trimesh.collision.CollisionManager()
    c.add_object("a", a)
    return c.min_distance_single(b)


def evaluate(final, first):
    """Return (success, info) for the final frame; components: 0 obj, 1 pad, 2 back, 3 pad, 4 back."""
    parts = trimesh.load(final).split(only_watertight=False)
    parts0 = trimesh.load(first).split(only_watertight=False)
    if len(parts) != 5 or len(parts0) != 5:
        raise RuntimeError("final mesh has %d components (expected 5)" % len(parts))
    d1, d2, dp = mind(parts[0], parts[1]), mind(parts[0], parts[3]), mind(parts[1], parts[3])
    contact = d1 <= 1e-2 and d2 <= 1e-2 and dp >= 1e-2   # same thresholds as upstream
    pad_lift = 0.5 * ((parts[1].centroid[1] - parts0[1].centroid[1]) + (parts[3].centroid[1] - parts0[3].centroid[1]))
    obj_lift = parts[0].centroid[1] - parts0[0].centroid[1]
    lifted = pad_lift > 0 and obj_lift >= 0.5 * pad_lift
    info = "d(obj,pads)=%.4f/%.4f d(pad,pad)=%.3f lift obj/pads=%.2f/%.2f cm" % (d1, d2, dp, obj_lift, pad_lift)
    return int(contact and lifted), info

with open(os.path.join(ROOT, "dexgrasp_data/phys_grasps_json/%s.json" % a.obj)) as f:
    phys = json.load(f)

grasps = [int(g) for g in a.grasps.split(",") if g.strip()]
rows, ok_all = [], True
outbase = "demo_%s" % a.obj
for gi in grasps:
    phys_succ = sum(t["result"] for t in phys[5 * gi:5 * gi + 5])
    for tr in range(a.trials):
        seed = a.seed + 1000 * gi + tr
        before = set(glob.glob("output/%s/%s_%d_*" % (outbase, a.obj, gi)))
        cmd = [sys.executable, "-c",
               "import sys,runpy,numpy,random; numpy.random.seed(%d); random.seed(%d); "
               "sys.path.insert(0,'tools/grasping'); sys.argv=['phys_grasp_ipc.py']+sys.argv[1:]; "
               "runpy.run_path('tools/grasping/phys_grasp_ipc.py', run_name='__main__')" % (seed, seed),
               a.obj, str(gi), "--output_dir", outbase] + a.extra.split()
        t0 = time.time()
        try:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=a.timeout)
            log, rc = p.stdout.decode(errors="replace"), p.returncode
        except subprocess.TimeoutExpired as e:
            log, rc = (e.stdout or b"").decode(errors="replace"), "timeout"
        dt = time.time() - t0
        new = sorted(set(glob.glob("output/%s/%s_%d_*" % (outbase, a.obj, gi))) - before)
        outdir = new[-1] if new else None
        if outdir:
            with open(os.path.join(outdir, "demo_stdout.log"), "w") as f:
                f.write(log)
        frames = sorted(glob.glob(os.path.join(outdir or "/nonexistent", "*.obj")))
        nums = sorted(int(m.group(1)) for fpath in frames
                      for m in [re.search(r"(\d+)\.obj$", os.path.basename(fpath))] if m)
        sim, final, info = None, None, ""
        if nums:
            final = os.path.join(outdir, "test_%d.obj" % nums[-1])
            try:
                sim, info = evaluate(final, os.path.join(outdir, "test_%d.obj" % nums[0]))
            except Exception as e:
                print("[demo]   evaluation error: %s" % e)
        if sim is None:
            ok_all = False
            print("[demo]   tail of log:\n" + "\n".join(log.splitlines()[-15:]))
        phys_label = 1 if phys_succ >= 3 else 0
        rows.append((gi, tr, sim, phys_succ, dt, len(nums), final))
        print("[demo] %s grasp %2d trial %d: IPC %s | physical %d/5 (%s) | frames %d | rc %s | %.1f s | %s"
              % (a.obj, gi, tr, {1: "SUCCESS", 0: "FAILURE", None: "N/A"}[sim], phys_succ,
                 "robust" if phys_label else "non-robust", len(nums), rc, dt, info), flush=True)

ev = [r for r in rows if r[2] is not None]
agree = sum(1 for r in ev if r[2] == (1 if r[3] >= 3 else 0))
tp = sum(1 for r in ev if r[2] == 1 and r[3] >= 3); fp = sum(1 for r in ev if r[2] == 1 and r[3] < 3)
fn = sum(1 for r in ev if r[2] == 0 and r[3] >= 3); tn = sum(1 for r in ev if r[2] == 0 and r[3] < 3)
print("[demo] confusion vs physical majority (>=3/5): TP %d FP %d FN %d TN %d" % (tp, fp, fn, tn))
print("[demo] summary: %d simulations, %d evaluated, IPC success %d, agreement with physical majority label %d/%d, mean time %.1f s"
      % (len(rows), len(ev), sum(r[2] for r in ev), agree, len(ev), sum(r[4] for r in rows) / max(1, len(rows))))
print("[demo] RESULT: %s" % ("PASS" if ok_all and rows else "FAIL"))
sys.exit(0 if ok_all and rows else 1)
