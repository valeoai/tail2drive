# Runtime sources

Tail2Drive installs [carla_garage](https://github.com/autonomousvision/carla_garage) at commit `48e6a6dbcb133220333bd65e242fbc2b492bb15b`. The checkout supplies the Bench2Drive CARLA Leaderboard and ScenarioRunner components and the PDM-Lite expert. The installer fetches these from upstream and applies the [Tail2Drive port](standalone-runtime.patch) locally. The port carries the CARLA 1.0 compatibility changes, scenario registration, fixed-seed evaluation, and frame-level infraction evidence. Consult the license notices in the checkout for each component.

To install into a local CARLA 1.0 setup, run `python3 tools/install_tail2drive_runtime.py`. The default path is `.runtime/carla-garage/Bench2Drive`. For a custom location, set `CORNER_RUNTIME` to the installed `Bench2Drive` directory. Set `CARLA_ROOT` to the CARLA 1.0 installation and provide the matching Python API. Install the dependencies in [requirements.txt](requirements.txt) and Shapely 1.8.5.post1. The Dockerfile captures the supported Linux image configuration.

See the [baseline results](RESULTS.md) for the runtimes and evaluation settings used in the reported runs.
