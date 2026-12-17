# Tail2Drive 75-route evaluation

**Requires CARLA 1.0 with AdditionalMaps 1.0.** CARLA 0.9.x (the version used by Bench2Drive and Fail2Drive) is not supported: the content packs and several maps exist only for 1.0.

The [manifest](manifest.json) pins 75 CARLA routes by SHA-256. Evaluation uses seed 1 for every route. The repository includes a rule-based expert, the [YAML specs](../../specs/) of the 75 scenarios, and tools to compile YAML scenarios, run expert and blind checks, and render clips.

Revision `2026-12-17-75-routes` extends the original 60 routes with 15 more and revises two of the 60 (`bikebox-0001` and `flagger-0001`: a painted stop line now marks where to hold for the flagger). Scores from earlier revisions are not comparable on those two routes. Route ids inside the XML files (`<route id=...>`) are not unique; identify a route by its file name, which is also its scenario id.

## Install

Use Linux with an NVIDIA GPU and Docker with NVIDIA Container Toolkit. Docker is the supported path. From the repository root:

```sh
docker build -t tail2drive -f release/tail2drive-75/Dockerfile .
```

The image uses CARLA 1.0 and installs AdditionalMaps and the [pinned evaluator and expert](RUNTIME.md). Download `carla-content-packs.tar.gz` from the [v1.0.0 release](https://github.com/valeoai/tail2drive/releases/tag/v1.0.0) and place it at the repository root. The [pack manifest](pack-manifest.json) lists the required packs.

```sh
sha256sum -c release/tail2drive-75/pack-archive.sha256
mkdir -p content-packs
tar -xzf carla-content-packs.tar.gz -C content-packs
docker run --rm --gpus all -it \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="$(id -un)" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -v "$PWD:/bench" -v "$PWD/content-packs:/packs:ro" \
  -e CORNER_PACKS=/packs -w /bench tail2drive bash
```

### Hardware and requirements

| GPU | Status |
| --- | --- |
| NVIDIA A100 | Tested: all routes, rendering and every baseline |
| NVIDIA L40S | Tested: CARLA and rendering work (about 4 GB of VRAM for the server). The BridgeDrive baseline crashed there in bf16, a problem of that policy, not of the benchmark |
| NVIDIA V100 | CARLA 1.0 starts only without rendering: enough to compile routes, not to film or run camera-based agents |
| NVIDIA H100 | Not tested |

Headless rendering needs NVIDIA's Vulkan driver file pointing at the EGL library. The Dockerfile writes it to `/etc/vulkan/icd.d/nvidia_icd.json` and sets `VK_ICD_FILENAMES`. Outside that image, create the same file, otherwise Vulkan falls back to a CPU driver or fails to start.

Running without Docker is possible but not supported. You then need at least: glibc 2.34 for the CARLA 1.0 server (Ubuntu 22.04 or newer), Python 3.10 for the CARLA wheels, and git 2.35 for `tools/install_tail2drive_runtime.py`. Set `CARLA_ROOT`, `CORNER_RUNTIME` and `CORNER_PACKS` explicitly ([runtime sources](RUNTIME.md)); some defaults are paths on the maintainers' machines.

## Run the benchmark

Start CARLA and check the route manifest from inside the container:

```sh
bash gates/start_render_server.sh 2000
python3 tools/run_tail2drive.py --verify-only
python3 tools/run_tail2drive.py --agent expert/corner_expert.py \
  --port 2000 --only busstop-0006 --output runs/smoke
```

A custom SENSORS-track agent implements `AutonomousAgent` and exports `get_entry_point()`. Put your agent and checkpoint in `my-method/` under the repository root on the host. The container command above mounts that directory under `/bench`.

```sh
python3 tools/run_tail2drive.py --agent /bench/my-method/my_agent.py \
  --agent-config /bench/my-method/my_checkpoint --port 2000 --output runs/my-method
```

Use a new output directory per invocation. The runner writes `results.csv`, checkpoints, logs, contact traces, and front-camera film when the agent exposes an RGB camera. The blocked-vehicle criterion requires 2 m of planar displacement from the last position that reset the timer within 60 seconds of simulation time by default. Record the seed and runtime with any reported result. Repeating a seed can still produce different trajectories or scores in CARLA. Install your agent's Python packages in a derived image and use `--agent-pythonpath` for additional import locations. See the [score definition](../../docs/scoring.md).

## Create a scenario

Use the container from the install section with the asset packs mounted and CARLA running on port 2000. Run the commands from the repository root.

### 1. Start from a YAML example

The [Town_C detached trailer](../../specs/falls_from_vehicles/trailerbreak-0001.yaml), [bus pulling out](../../specs/anticipation_courtesy/busstop-0006.yaml), [child chasing a ball](../../specs/anticipation_courtesy/ballchild-0101.yaml), and [late pedestrian crossing](../../specs/rare_road_users/latewalk-0017.yaml) cover different trigger and response patterns. For a variation of an existing family, keep its `actors[].motion.type` and edit the parameters in YAML. The [specs of all 75 scenarios](../../specs/) are further examples, grouped by category. The pinned route XML is authoritative: the specs are the sources the routes were compiled from (three of them, `multithreat-0002`, `redx-0009` and `schoolbus-0001`, are reconstructed from their routes). Asset ids follow `static.prop.<prop name in lower case>`; [the asset list](../../docs/assets.md) gives every id per content pack.

The compiler does not yet reject unknown keys or motion types: a misspelled key is ignored, and an unknown `motion.type` spawns a prop that does not move. Check the compiled route's embedded spec and the films after each compile. Comments in the YAML are lost when the compiler rewrites it to record the `compiled` block, so keep notes in fields such as `hypothesis` or `source`.

The fields `map`, `location`, and `ego` describe the route. The `trigger`, `actors`, and actor placement and motion fields describe when and where the event happens. Use `oracle` to describe the expected safe response and check that the runtime implements that rule. The prose in `oracle` is a description for reviewers.

Create a working copy with a unique ID and remove the previous route and test results.

```sh
mkdir -p runs
python3 - <<'PYTHON'
from pathlib import Path
import yaml

source = Path("specs/falls_from_vehicles/trailerbreak-0001.yaml")
spec = yaml.safe_load(source.read_text())
spec["id"] = "my-trailer-0001"
spec["status"] = "proposed"
spec.pop("compiled", None)
spec.pop("gates", None)
Path("runs/my-trailer-0001.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
PYTHON
```

Edit `runs/my-trailer-0001.yaml` before compiling. Update the hypothesis and expected response for your case.

### 2. Compile, run a quick check, and inspect the films

```sh
python3 loop/compile_spec.py runs/my-trailer-0001.yaml --port 2000 --out runs/my-trailer-routes
python3 gates/run_gates.py runs/my-trailer-0001.yaml --port 2000 --dev --policy none
python3 gates/render_clips.py runs/my-trailer-0001.yaml --port 2000
```

The compiler selects a site, writes the route and its hazard-free twin XML, and records the paths and selected location in the YAML’s `compiled` block. The quick check runs a scenario-aware expert and the blind expert, which drives without the scenario-specific response. Read `runs/<date>/my-trailer-0001/dev.json` for activation and both outcomes. Open `clips/my-trailer-0001/expert.mp4` and `clips/my-trailer-0001/blind.mp4` to check visibility, trigger timing, whether the expert’s response looks plausible, and clearance in close passes. Edit the spec and recompile as you tune the case.

The compiler checks the site for a passing lane only for some motion types (drops, static props, lane following). For roadside sites such as trees, and for family hazards, check the chosen stretch on the films. When a roadside anchor is found on the far side of the road, the compiler does not mirror the lateral offset: flip its sign and compile again.

### 3. Run the acceptance gates

```sh
python3 gates/run_gates.py runs/my-trailer-0001.yaml --port 2000 --policy none
python3 gates/speed_gate.py runs/my-trailer-0001.yaml --port 2000 --speeds 0.6 1.0 1.3
```

| Check | What to look for |
| --- | --- |
| Gate 1 · Runs and repeats | The scenario builds, activates, and repeats with a consistent contact verdict, status, and time to collision. |
| Gate 3 · Solvable | The expert completes the required response with adequate clearance and no disqualifying infraction. A successful terminal hold can count where the oracle allows it. |
| Gate 4 · Nontrivial | The blind expert or a policy run with the full gates hits the hazard or fails the applicable oracle. Explicit control scenarios are exempt. |
| Gate 8 · Twin | The expert completes the same route without the hazard and without disqualifying infractions. The gate records a skip for specs with `twin: false`, including the trailer example. |
| Gate 9 · Approach speeds | Check hazard activation and expert solvability at each tested speed. If the blind expert fails at nominal speed, the gate checks that it fails at the other tested speeds too. |

A hazard without collision geometry (a hole, paint, a lead line) produces no CARLA collision: CARLA's own Driving Score stays at 100 when a car drives through it. Tail2Drive scores it through the hazard monitor, which records the contact and applies the hazard factor ([scoring rules](../../docs/scoring.md)). Make sure the monitor covers such a hazard and that gate 4's blind run registers it.

Read each `pass` field in `runs/<date>/my-trailer-0001/gates.json` and `runs/<date>/my-trailer-0001/speed/speed.json`. The full gate runner also records the verdict in the YAML. The per-run folders contain the evaluator logs, checkpoints when available, and hazard monitor records. Check any surprising verdict against the film and monitor. Keep the final YAML, compiled routes, gate results, and review films together.

To run your own SENSORS-track agent on the new scenario, use the compiled spec with the gate runner.

```sh
python3 gates/run_gates.py runs/my-trailer-0001.yaml --port 2000 \
  --only policy --policy custom --agent /bench/my-method/my_agent.py \
  --agent-config /bench/my-method/my_checkpoint
```

### 4. Add a new hazard family or package a new release

For new behavior, use an [existing scenario family](../../scenarios/families/) as a template. The [family registry](../../scenarios/families/__init__.py) discovers modules and describes their hooks for construction, site selection, the expert’s response, and oracles. Wire the intended safe response and contact tests into the runtime, then run the same validation workflow.

You can design and gate scenarios directly with these tools. The benchmark runner validates the fixed 75-route release; new scenarios enter through a new release with an updated manifest.

## Contribute a scenario

Open a pull request against `main` with one scenario per pull request:

- the spec under `specs/<category>/<id>.yaml`, and the compiled route and its twin under `routes/<category>/`
- for a new family, the module under `scenarios/families/`, and for new props the asset source under `assets/sources/` (the maintainers build and publish the content pack)
- the gate results (`gates.json`, `speed/speed.json`) and the expert and blind films, attached to the pull request or linked
- a short note on what is new compared with the existing 75 scenarios and with other benchmarks (Bench2Drive, Fail2Drive, HiDrive)

The maintainers review the films, rerun the gates and the baseline policies, and add accepted scenarios to the next release's manifest. Do not edit `release/` in a contribution.
