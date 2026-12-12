---
venue: ICRA
year: 2022
repo: BerkeleyAutomation__ipc-graspsim
url: https://github.com/BerkeleyAutomation/ipc-graspsim
commit: 7204ae1
paper: "IPC-GraspSim: Reducing the Sim2Real Gap for Parallel-Jaw Grasping with the Incremental Potential Contact Model"
languages: C++, Python
ros: none
upstream_docker: Dockerfile works (builds IPC_bin; runtime needs ruamel.yaml<0.18 and a /build path fix)
replication_files: docker/Dockerfile.demo, docker/demo/run_grasps.py
base_image: ubuntu:20.04 (via upstream docker/Dockerfile -> osrr/berkeleyautomation__ipc-graspsim:upstream)
gpu_required: "no"
data: "bundled (data.zip: cube_3cm mesh + 125 physical YuMi grasp trials, YuMi pad meshes)"
demo: IPC close-and-lift simulation of 8 cube_3cm grasps (headless, ~1.7 min), success test on final frame vs physical trials
run_command: docker build -t osrr/berkeleyautomation__ipc-graspsim:upstream -f docker/Dockerfile . && docker build -t osrr/berkeleyautomation__ipc-graspsim:demo -f docker/Dockerfile.demo . && docker run --rm --name osrr_ipcgrasp --cpus 6 osrr/berkeleyautomation__ipc-graspsim:demo
result: success
result_detail: "cube_3cm all 25 grasps simulated (5.6-19 s each, 4m44s total): IPC success 20/25, agrees with physical majority label 21/25 (TP 18 FP 2 FN 2 TN 3); default 8-grasp demo 6/8, RESULT: PASS"
fixes: pin ruamel.yaml<0.18 (autolab_core YamlConfig uses removed yaml.load); symlink /build -> /IPC_sim/build (batch.py dirname('batch.py') bug); bake tools/ + unzipped data.zip into image instead of bind mounts; re-implement stale compare_ipc_phys.check_collision for 5-component output + lift check
image_size: 7.0 GB
build_minutes: 57
work_minutes: 100
date: "2026-12-05"
---

## Summary

IPC-GraspSim is a modified copy of the IPC (Incremental Potential Contact) C++ simulator with a
`grasp` animation script: two deformable silicone YuMi pads close on a tet-meshed object resting
on a frictional ground and, once the pads' elastic energy exceeds a threshold, lift it. The
upstream `docker/Dockerfile` (Ubuntu 20.04) built without changes (57 min, almost all of it slow
network downloads of apt/pip packages and CMake-time git clones of libigl, TBB, CLI11, etc.;
compiling took about 2 min). Two runtime issues were fixed in a new layer `docker/Dockerfile.demo`.
The demo runs the upstream pipeline (`tools/grasping/phys_grasp_ipc.py` -> `batch.py` -> `IPC_bin`
offline) on the bundled `cube_3cm` grasps, evaluates the final frame and compares it with the
physical YuMi trials stored in the bundled JSON. All 25 grasps simulate in 4m44s on 6 CPUs.
IPC agrees with the physical majority label on 21/25 grasps (precision 0.90, recall 0.90).

## Repository

- `src/` IPC core (`main.cpp` -> `IPC_bin`, `AnimScripter.cpp` script `grasp`, close-then-lift
  switch in `TimeStepper/Optimizer.cpp`), `cmake/` fetches libigl/OSQP/TBB/spdlog/CLI11/Catch2/
  exact-ccd/amgcl at pinned commits during the CMake configure step.
- `batch.py` wraps `build/IPC_bin 100 <scene> t8 --output <dir>` (100 = offline mode).
- `tools/grasping/phys_grasp_ipc.py <obj> <ind>` reads the physical grasp pose (`json[ind*5]`),
  adds Gaussian pose noise (1 mm / 0.003 rad), backs the pads off until collision-free, writes the
  IPC scene (x100 scale; object density from a mass table; pad E=1e8, mu=0.3, 2 s, dt=0.02) and runs it.
- `tools/grasping/compare_ipc_phys.py`: success test plus AP/AR against physical labels (stale, see below).
- `data.zip` -> `dexgrasp_data/`: only `cube_3cm` (25 grasps x 5 physical trials) is bundled. The
  other paper objects have to be fetched from the Dex-Net REACH dataset and converted.
- Upstream `docker/Dockerfile`, `build.sh`, `run.sh` (these bind-mount `tools/`, `output/` and `dexgrasp_data/`).

## Steps

1. Read README, Dockerfile, scripts and sources. CPU-only C++ simulator, no NN, so in scope.
2. Built the upstream Dockerfile untouched as `osrr/berkeleyautomation__ipc-graspsim:upstream`
   (`make -j4`, under the 6-job limit). It succeeded. The mesa 18.3.3 deb from `mmatl/travis_debs`
   still downloads, and `intel-mkl` installs non-interactively. Network was slow (about 130 KB/s
   from GitHub), so the build took 56 min.
3. Wrote `docker/Dockerfile.demo` on top of it. It copies `tools/`, unzips `data.zip` into
   `/IPC_sim/dexgrasp_data` inside the image (not into the repo tree) and adds `docker/demo/run_grasps.py`.
4. First run: `ModuleNotFoundError: pose_rv`, because my runpy wrapper did not add
   `tools/grasping` to `sys.path`. Fixed in the wrapper. The wrapper seeds numpy so that the
   pose noise is reproducible.
5. `AttributeError: "load()" has been removed` from ruamel.yaml 0.18 in `autolab_core.YamlConfig`
   (the upstream Dockerfile pip-installs unpinned packages). Fix: `pip install "ruamel.yaml<0.18"`.
6. `/bin/sh: 4: /build/IPC_bin: not found`. `batch.py` uses `os.path.dirname(__file__) + '/build/IPC_bin'`
   and is invoked as `python3 batch.py`, so the dirname is empty. This bug also affects upstream
   `run.sh`. Fix: `ln -s /IPC_sim/build /build` in the demo image.
7. The simulation then ran (about 20 s, 101 frames `test_0..100.obj`). The upstream
   `check_collision` cannot be applied as written: it asserts 3 mesh components but indexes [2]
   and [4], and the current output has 5 components (object, pad, backing, pad, backing; order
   verified from vertex counts and centroids). Its AP/AR script also reads a hard-coded
   `~/cmk_deformable/...` Isaac Gym baseline file. I re-implemented the test with the same
   thresholds (object within 1e-2 of both pads, pads at least 1e-2 apart) on components 0/1/3,
   and added a lift check (object rises by at least 50 % of the pad lift). Per-frame tracking of
   grasp 0 shows the pads closing until t of about 0.8 s, then object and pads rising together by 2.7 cm.
8. Ran all 25 grasps (1 noisy trial each, seed 0), then the default 8-grasp demo. The default demo
   reproduced the same per-grasp results.

## Result

All 25 cube_3cm grasps (`-e DEMO_GRASPS=0,...,24`), 6 CPUs:

```
[demo] cube_3cm grasp  0 trial 0: IPC SUCCESS | physical 5/5 (robust) | ... | 16.6 s | d(obj,pads)=0.0000/0.0000 d(pad,pad)=2.696 lift obj/pads=2.68/2.70 cm
[demo] cube_3cm grasp  2 trial 0: IPC SUCCESS | physical 1/5 (non-robust) | ... | 9.5 s | ...
[demo] cube_3cm grasp  6 trial 0: IPC SUCCESS | physical 1/5 (non-robust) | ... | 17.3 s | ...
[demo] cube_3cm grasp  8 trial 0: IPC FAILURE | physical 2/5 (non-robust) | ... | 16.3 s | d(obj,pads)=4.0640/1.9443 d(pad,pad)=2.450 lift obj/pads=0.23/2.45 cm
[demo] cube_3cm grasp 10 trial 0: IPC FAILURE | physical 4/5 (robust) | ... | 11.7 s | d(obj,pads)=0.0126/0.0110 d(pad,pad)=0.007 lift obj/pads=-0.09/-0.00 cm
[demo] cube_3cm grasp 13 trial 0: IPC FAILURE | physical 5/5 (robust) | ... | 8.9 s | ...
[demo] cube_3cm grasp 19 trial 0: IPC FAILURE | physical 0/5 (non-robust) | ... | 8.5 s | ...
[demo] cube_3cm grasp 22 trial 0: IPC FAILURE | physical 0/5 (non-robust) | ... | 6.0 s | ...
(all other grasps: IPC SUCCESS, physical 4/5 or 5/5)
[demo] confusion vs physical majority (>=3/5): TP 18 FP 2 FN 2 TN 3
[demo] summary: 25 simulations, 25 evaluated, IPC success 20, agreement with physical majority label 21/25, mean time 11.3 s
[demo] RESULT: PASS
real	4m44.322s
```

Default demo (grasps 0,2,3,5,6,8,19,22): 6/8 agree (TP 3 FP 2 FN 0 TN 3), mean 12.4 s per grasp,
1m40s total, `[demo] RESULT: PASS`.

Two failure modes were observed. In grasp 8 the object slips out during the lift. In grasps
10/13/19/22 the pads close until they almost touch each other (pad-pad distance 0.002-0.007),
the energy threshold is never reached and no lift happens. Physically this corresponds to an
edge or corner grasp that misses.

Compared with the paper: the paper evaluates about 2,500 grasps on many objects against the
physical dataset and reports that IPC predicts physical outcomes better than an Isaac Gym baseline.
Only cube_3cm is bundled, so this is a qualitative, small-scale check: 84 % label agreement on
25 grasps. Timing (5.6-19 s per 2 s grasp on 6 CPU cores for this small cube) is consistent with
IPC being much slower than rigid-body simulators. I did not run the Isaac Gym baseline (it is not in this repo).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BerkeleyAutomation__ipc-graspsim.git
cd BerkeleyAutomation__ipc-graspsim
docker build --progress=plain -t osrr/berkeleyautomation__ipc-graspsim:upstream -f docker/Dockerfile .
docker build --progress=plain -t osrr/berkeleyautomation__ipc-graspsim:demo -f docker/Dockerfile.demo .
docker run --rm --name osrr_ipcgrasp --cpus 6 osrr/berkeleyautomation__ipc-graspsim:demo
# all 25 grasps, keep meshes:
docker run --rm --name osrr_ipcgrasp --cpus 6 -e DEMO_GRASPS=$(seq -s, 0 24) \
  -v $PWD/output:/IPC_sim/output osrr/berkeleyautomation__ipc-graspsim:demo
```

Options: `DEMO_TRIALS` (noisy trials per grasp), `DEMO_SEED`, `DEMO_TIMEOUT`, and
`DEMO_EXTRA="--sharp"` (rectangular pads).

## Limitations / notes

- Only `cube_3cm` is bundled. The other paper objects (REACH dataset) were not fetched.
- 1 noisy trial per grasp instead of 5, and no AP/AR sweep. The upstream `compare_ipc_phys.py`
  is stale (3 vs 5 components, hard-coded Isaac Gym results path). The success test was
  re-implemented with the same thresholds plus a lift check. This is a documented deviation.
- `batch.py` hard-codes 8 BLAS/OMP threads, and the container is limited with `--cpus 6`.
- CPU-only; there is no GPU path. Visualization (Blender `render_grasp.py`) was not run. `anim.gif`
  is not produced in offline mode.
- The upstream image is 7 GB (intel-mkl, boost-all, llvm-6, opencv via autolab_core).
