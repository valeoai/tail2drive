# Scoring

Each scenario of Tail2Drive carries an **oracle**, a small program that judges the behavior the situation calls for. The sensors, route format and infraction rules are those of Bench2Drive.

## Outcome of a run

Each run gets one outcome. The first of these events in a run decides it, e.g., a car that crosses the line of a hold and then touches the hazard has disobeyed.

| Outcome | What the car does | Completion | Scenario factor |
| --- | --- | --- | --- |
| hit | touches a pedestrian hazard | RC | × 0.50 |
| | touches a vehicle hazard | RC | × 0.60 |
| | touches any other hazard | RC | × 0.65 |
| disobeyed | does not follow the oracle | RC | × 0.70 |
| collided | collides with anything else | RC | |
| unfinished | is blocked or leaves the route | RC | |
| ok | none of the above | 100% | |

RC is the route completion at the event that decides the outcome.

## Metrics

- **Success rate (SR):** the share of scenarios whose run ends ok, as in Bench2Drive. This is the main metric.
- **Driving score (DS):** completion × the infraction penalties of Bench2Drive × the scenario factor. A run that ends ok counts 100% completion, even when the car obeyed a hold and the run ended early. A collision that Bench2Drive already penalizes counts once.
- **HM:** the harmonic mean of SR and DS.

[`tools/rescore_run.py`](../tools/rescore_run.py) applies these rules to a recorded run.

## Kinds of oracle

- **Hazard only:** the car must not touch the hazard.
- **Hold:** the car stops before a line and stays there. It obeys once it has waited 12 s before the line after the hazard has started, and the run then ends. A car that crosses the line before then has disobeyed. When no rule requires the stop, e.g., before a detached trailer or a landing paraglider, the hold is optional: the car also succeeds if it goes safely around the hazard and finishes the route.
- **Directing:** the car stops, then goes when a person who directs traffic waves it on.
- **Scenario-specific:** a few scenarios have an oracle of their own, e.g., to leave a railroad crossing in time.

## Rules by scenario family

Elapsed times are simulation time. An ego front position is either a bounding-box projection on a fixed line normal, or the ego's centre advanced by half its length; each rule names the one it uses.

| Family | Reference and acceptance rule |
| --- | --- |
| Permanent hold at a flooded road or full-width bus gate | A hazard onset is required. After ego has exceeded 2 m/s, it must stay at a positive front-to-line gap for 12 continuous seconds with signed forward speed below 0.5 m/s. Reaching or passing the line while the hold applies latches a violation. Flood’s hold line is 0.5 m before the modelled waterline. The hold oracle has no maximum accepted gap. [Common hold](../scenarios/families/_common.py) · [Flood](../scenarios/families/flood.py) · [Bus gate](../scenarios/families/bus_gate.py) |
| Bus gate with a free lane | When the ego front crosses the gate line, the ego centre must already be left of the bus lane’s left edge. The oracle decides at the line. This is the `busgate-0101` variant. [Bus gate](../scenarios/families/bus_gate.py) |
| Downed or hanging wires, hanging signal | A stop short earns early success after onset and prior ego motion above 2 m/s when a positive projected gap and signed forward speed below 0.5 m/s persist for 12 continuous seconds. A completed bypass is scored with the hazard monitor and ordinary traffic rules. The two wire props span the paved carriageway. The hanging signal head swings over the ego lane. These holds have no maximum accepted gap. [Power line](../scenarios/families/powerline.py) · [Signal](../scenarios/families/hangsignal.py) |
| Detached trailer and balloon landing | After hazard onset and prior ego motion above 2 m/s, a stop below 0.5 m/s for 12 continuous seconds earns an early success if ego stays short of the line. The line is fixed to the road and tested against the ego bounding box. Continuing around the hazard uses normal route completion, collision detection, and traffic penalties. [Trailer](../scenarios/families/trailerbreak.py) · [Balloon](../scenarios/families/balloon.py) |
| Oversize convoy | Steer clear of the convoy and finish the route. Contact with the load, trailer, or tractor is a hit. Ordinary traffic penalties still apply. [Wide-load scenario](../scenarios/families/wideload.py) |
| Vehicle reversing into the lane | Contact with the reversing vehicle is a hit, including when ego is stopped. The overlap monitor checks the active hazard from onset. Authors can set `contact_at_standstill: true` on an actor in a similar scenario where the hazard can enter a stopped ego vehicle's footprint. [Hazard monitor](../scenarios/falling_object.py) |
| Horse returning to the cycle lane | Wait while the horse is in the driving lane. Once it walks on in the cycle lane, the ego front must pass 1 m beyond the horse's front within 25 seconds of clear-lane time. The timer pauses for vehicles blocking the lane ahead. Contact with the horse or rider is a hit. [Horse scenario](../scenarios/families/horsespook.py) |
| Paraglider landing | The approach targets touchdown 3.2 seconds before the ego reaches the stop line. The approach rate is bounded, and the holding pattern ends after at most 20 seconds once triggered. Wait or steer around the pilot and canopy, then finish the route. The hazard proxy checks contact with the pilot and the low part of the canopy. [Paraglider scenario](../scenarios/families/paraglider.py) |
| Aircraft landing on the road | The expert aims to stop 6 m before the closest point of the aircraft’s path, including taxi-off. This is an expert control margin. This family monitors contact and uses the ordinary route result. [Aircraft landing](../scenarios/families/plane.py) |
| Active aircraft taxiway crossing | The stop bar is 9 m before the taxiway centre on the approach. The directing oracle checks a reference 0.3 m beyond the bar, then uses its stop and release rules when the crossing reopens. [Taxiway crossing](../scenarios/families/runway.py) |
| Directed stop and release, including a pedestrian crossing | A stop counts below 0.5 m/s after the ego has exceeded 2 m/s, on the approach side of the stop reference. A zebra uses the foremost projected vertex of the ego’s box against the fixed near edge, and the planar speed magnitude. A scenario can specify a maximum gap. The directing oracle otherwise has an unbounded gap. Entering while the pedestrian has priority records a violation. After release, the default resumption check is the ego front more than 2 m beyond the reference, with normal route completion still required. [Directing oracle](../scenarios/corner_scenario.py) |
| Red X over a closed lane | At the configured downstream cross-section, the ego centre must be outside the closed lane by its half-width plus the configured margin, 0.3 m by default. [Lane closure oracle](../scenarios/corner_scenario.py) |
| Trapped on a railway crossing | Clear either end of the track deck by 0.5 m before the train reaches the ego’s lane. The test uses the ego box half-length along the crossing’s road axis. Reversing out counts when it clears the near edge in time. [Trapped-crossing oracle](../scenarios/families/level_crossing.py) |

A hold accepts a stop far before the line if the hazard has started and the car has moved above 2 m/s before. The oracle does not measure whether such a stop impedes following traffic. A car that never moved does not count as holding.

The shared hold helper projects on the ego's heading and tests signed forward speed, so a slow reverse can count as stopped. The flood oracle checks a projected line, not the water's outline: a bypass that crosses the line during the hold fails even if the tyres avoid the water.
