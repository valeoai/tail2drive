<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/logo-dark.svg"><img src="docs/img/logo.svg" alt="Tail2Drive" width="480"></picture></p>

<h3 align="center">A Collaborative Benchmark for Long-Tail Driving</h3>

<p align="center">
Éloi Zablocki* · Elias Ramzi* · Ellington Kirby · Amaia Cardiel · Monika Wysoczańska · Alexandre Boulch · Andrei Bursuc · Matthieu Cord<br>
<sub>valeo.ai · Sorbonne Université · Université Grenoble Alpes &nbsp;·&nbsp; * core contributors</sub><br>
<a href="https://valeoai.github.io/tail2drive/"><b>Project page</b></a> · <a href="https://arxiv.org/abs/2612.29206"><b>Paper</b></a>
</p>

<p align="center"><img src="docs/img/teaser.gif" alt="Twelve Tail2Drive scenarios, each driven by a policy trained on Bench2Drive" width="100%"></p>

Driving policies now score close to a privileged expert on Bench2Drive. **Tail2Drive** puts them in situations that no benchmark covers: a light aircraft landing on the road, a car sliding off a transporter, a dog's lead stretched across the lane, a flagger who holds the traffic. It has **75 rare scenarios** in closed loop in CARLA 1.0, and each comes with an **oracle** that judges the behavior the situation calls for, e.g., stop before the floodwater and stay there.

Policies run without modification: Tail2Drive uses the sensors, route format and infraction rules of Bench2Drive.

| Policy | Success rate on Tail2Drive |
| --- | ---: |
| MCL-VLA | 9.3% |
| BridgeDrive | 8.0% |
| BLUE | 8.0% |
| SimLingo | 6.7% |
| TFv6 | 5.3% |
| TF++ | 1.3% |

## Get started

- **Evaluate a policy:** [install and run the benchmark](release/tail2drive-75/README.md). It needs CARLA 1.0 and the content packs attached to the [v1.0.0 release](https://github.com/valeoai/tail2drive/releases/tag/v1.0.0).
- **Write a scenario:** [create and check a scenario](release/tail2drive-75/README.md#create-a-scenario).
- **Contribute:** the long tail has no end, and the benchmark grows generation after generation. [Propose or submit a scenario](release/tail2drive-75/README.md#contribute-a-scenario).

More: [all results](release/tail2drive-75/RESULTS.md) · [scoring rules](docs/scoring.md) · [scenario specs](specs/) · [project page source](website/)

## License

Tail2Drive is released under the [Apache License 2.0](LICENSE).

## Citation

```bibtex
@article{zablocki2026tail2drive,
  title   = {Tail2Drive: A Collaborative Benchmark for Long-Tail Driving},
  author  = {Zablocki, {\'E}loi and Ramzi, Elias and Kirby, Ellington and Cardiel, Amaia and Wysocza{\'n}ska, Monika and
             Boulch, Alexandre and Bursuc, Andrei and Cord, Matthieu},
  journal = {arXiv preprint arXiv:2612.29206},
  year    = {2026}
}
```

## Acknowledgments

We thank Milan Bulat for helpful discussions. This work was granted access to the HPC resources of IDRIS under the allocation A0201016203 made by GENCI. This work was supported by the European Union’s Horizon Europe research and innovation programme under grant agreement number 101214398 (ELLIOT).
