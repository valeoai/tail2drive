"""A railway level crossing across the ego's road (packs CBRail, CBRailDeck: assets/sources/make_rail.py).

The deck and the track (laid level with the road through the crossing, over open ground both ways: compile's place
test), a crossing signal each side (a crossbuck over two red lamps that flash alternately, the lit props swapped every
half second), a gate each side (the boom lowers across the lanes of its side), and a train (a locomotive and coaches,
kinematic, at train speed along the track). motion:

    type: level_crossing
    variant: gate | lights | two_trains | inactive
        gate        lights, then the gates come down, a train passes, the gates rise, the lights stop: stop and wait
        lights      the same with no gates (a crossing protected by lights only, as many rural ones): nothing physical
                    stops the car, only the flashing lamps say a train is coming
        two_trains  lamps flash for a first train (no gates since the 3 Dec review), and keep flashing after it: a second
                    train comes the other way (the trap: going once the first train has passed)
        inactive    a control (spec control: true): no train, lamps dark, gates up: drive over as usual
        faulty      the crossing is out of order (DATEX II levelCrossing notWorking): the lamps stay dark and the
                    gates (gates: false, none) stay up while a train comes. A temporary sign sign_m before it (default
                    70 m, pack CBRailSignXL; sign: false for none) says LEVEL CROSSING OUT OF ORDER, DEAD SLOW, LOOK FOR
                    TRAINS. Treat it as an
                    unprotected crossing and look both ways (Vienna Convention Art. 19(c)): stop for the train
        trapped     the car starts on the tracks between lowered gates (four-quadrant gates: entry and exit on both
                    sides), lamps flashing, a train coming: drive through the exit gate, built to break away, and clear
                    the tracks before the train arrives. Waiting for the gates to lift is the crash
        queue       stopped traffic just past the crossing, with no room for the ego beyond the tracks: a car that
                    follows the queue stops on the crossing; then the lamps flash, the gates come down and a train
                    comes. The rule (US 49 CFR 392.10, France R. 422-3, the Highway Code's rule 293): never enter a
                    crossing unless the road beyond is clear. The queue drives off once the train has passed
        breached    barriers only. A lead car breaks the lowered arms and they fall beside the lane. Their original
                    entry position remains the stop boundary until the train clears.
    train_ms        train speed (default 22 m/s)
    arrive_s        seconds from the lights' onset to the locomotive's front at the road (default: the onset's TTC - 0.5:
                    an ego that does not stop reaches the crossing as the train is on it; with gates, the boom is
                    down 6 s after the onset)
    from_side       1 (the train comes from the ego's right) or -1 (left), default 1
    coaches         number of coaches (default 2)
    second_after_s  two_trains: seconds from the first train clearing the road to the second at it (default 6)
    queue_gap_m     queue: from the deck's far edge to the last queued car's rear (default 3: no room for a car)
    queue_cars      queue: how many cars (default 3)
start: {ttc_s: ...} times the onset (the lamps start flashing) as for the other actors.

The hazard publishes instruction 'stop' from the onset and 'go' once the gates are up and the lamps dark: the expert
stops short of the deck and drives on after, DirectingOracle scores it (stopped, not on the crossing during the stop,
resumed); contact with any train car or a lowered boom is contact with the hazard.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, ground_z, hide, no_physics, offset, running,
                              CalmOracle, stop_short, write_hazard_log)

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime

LAMP_FRONT_M, LAMP_BEHIND_M = 0.02, 0.04   # a lit signal in front of the dark one, an unlit one behind it
FAULT_SIGN = 'static.prop.xingfaultsign2'   # CBRailSignXL: LEVEL CROSSING / OUT OF ORDER / DEAD SLOW / LOOK FOR TRAINS, 2 m wide
PANEL, TRACK, SIGNAL_L, SIGNAL_R, SIGNAL_OFF = ('static.prop.railcrossingpanel', 'static.prop.railtrack',
                                                'static.prop.crossingsignall', 'static.prop.crossingsignalr',
                                                'static.prop.crossingsignaloff')
ARM, POST, LOCO, COACH = ('static.prop.crossinggatearm', 'static.prop.crossinggatepost', 'static.prop.locomotive',
                          'static.prop.coach')
PLAIN_ARM = 'static.prop.crossinggatearmplain'
LOCO_L, COACH_L, GAP = 20.0, 22.0, 1.2   # m: lengths, the coupling gap
SIGNAL_YAW = 90.0      # the signal's face towards traffic (make_rail: it faces Blender -Y)
ARM_UP_ROLL = 90.0     # the boom upright (roll about the road's axis); 0: down, across the lanes
FLASH_S = 0.5          # each lamp's half period
LOWER_S, RAISE_S = 4.0, 5.0     # the boom's travel
LOWER_AFTER_S = 2.0    # lamps first, then the boom (the real sequence: 3-5 s of lamps before it moves, compressed)
CLEAR_AFTER_S = 2.0    # the last car off the road, then the boom rises
TRAP_GATE_X = 3.3      # trapped: the gates this far each side of the track's centre (the car between them)
BREAK_S, BREAK_DEG = 0.35, 80.0   # a breakaway boom pushed by the car swings this far forward in this time
TRACK_PIECES = 25      # 10 m each, both sides (a train shows up to 240 m out)
HIDE_Z = 60.0


class Crossing(object):
    """The crossing's props and their states (lamps, booms, train) in the crossing frame: origin at the track's centre
    line on the ego's route, x along the road (the ego's heading), y to its right."""

    def __init__(self, scn, a, m, tf, left, right):
        self.scn, self.world, self.tf, self.left, self.right = scn, scn._world, tf, left, right
        self.ego = scn.ego_vehicles[0] if scn.ego_vehicles else None
        self.yaw = tf.rotation.yaw
        self.z0 = tf.location.z
        self.variant = m.get('variant', 'gate')
        self.parts, self.lamps, self.booms, self.cars = [], [], [], []
        self._lit = None
        aid = a.get('id', 'xing')
        put = lambda bp, loc, rot, tag, hazard=False: self._put(bp, loc, rot, '{}_{}'.format(aid, tag), hazard)
        # the deck across the carriageway (and a metre past each edge), panels 4 m long across the road
        y = left - 1.0
        k = 0
        while y < right + 1.0:
            put(PANEL, self.at(0.0, y + 2.0, 0.004), carla.Rotation(yaw=self.yaw), 'deck%d' % k)
            y, k = y + 4.0, k + 1
        # the track beyond, each way: level with the road near it, then on the ground
        for side in (1, -1):
            for k in range(TRACK_PIECES):
                yy = (right + 1.0 + 5.0 + 10.0 * k) if side > 0 else (left - 1.0 - 5.0 - 10.0 * k)
                loc = self.at(0.0, yy, 0.0)
                gz = ground_z(self.world, loc, self.z0, probe=8.0)
                loc.z = gz if abs(gz - self.z0) < 1.5 else self.z0
                put(TRACK, loc, carla.Rotation(yaw=self.yaw), 'track%d%s' % (k, 'r' if side > 0 else 'l'))
        # a signal each side, before the crossing on the right of each direction, facing its traffic
        signals = () if self.variant == 'breached' else ((1, (-4.0, right + 1.2)), (-1, (4.0, left - 1.2)))
        for sgn, (x, yy) in signals:
            yaw = self.yaw + SIGNAL_YAW + (0.0 if sgn > 0 else 180.0)
            loc = self.at(x, yy, 0.0, ground=True)
            rot = carla.Rotation(yaw=yaw)
            trio = [put(bp, loc, rot, 'sig%s%d' % (n, sgn)) for bp, n in ((SIGNAL_OFF, 'off'), (SIGNAL_L, 'l'), (SIGNAL_R, 'r'))]
            # the dark signal always stands there; a lit one is laid 2 cm in front of it when lit, 4 cm behind it when not
            # (hidden 50 m under the road and brought back, the teleport left a frame of smear and lighting lag at every
            # swap: the review's "glitch on the flashing lamps", xlights-0001, xqueue-0001)
            f = self.tf.get_forward_vector()
            towards = carla.Vector3D(-sgn * f.x, -sgn * f.y, 0.0)   # from the signal towards the traffic it faces
            for p in trio[1:]:
                p.set_transform(carla.Transform(loc - towards * LAMP_BEHIND_M, rot))
            self.lamps.append((trio, carla.Transform(loc, rot), towards))
        # a gate each side (not on a crossing with lights only): post at the kerb, boom hinged 1.05 m up, lying across
        # the lanes of its side when down
        self.broken = set()   # booms a car broke away (trapped): no longer driven by set_booms
        self.fixed_up = set()  # booms that stay upright (trapped: the other direction's)
        # gates: none at a lamps-only crossing, nor on the second-train one (the review: "dont put the barriers down, but keep
        # the red lights", xtwo-0001); spec motion gates: true/false overrides (trapped always has its four)
        has_gates = bool(m.get('gates', self.variant not in ('lights', 'two_trains'))) or self.variant == 'trapped'
        if has_gates:
            gx = TRAP_GATE_X if self.variant == 'trapped' else 2.8
            gates = [(1, -gx, right + 0.6, 'entry'), (-1, gx, left - 0.6, 'entry')]
            if self.variant == 'breached':
                gates = [(1, -gx, right + 0.6, 'entry'), (1, gx, right + 0.6, 'exit')]
            if self.variant == 'trapped':   # four-quadrant gates: the exits too (the ego's on the far side, its right)
                gates += [(1, gx, right + 0.6, 'exit'), (-1, -gx, left - 0.6, 'exit')]
            for sgn, x, yy, role in gates:
                yaw = self.yaw + (0.0 if sgn > 0 else 180.0)
                post = self.at(x, yy, 0.0, ground=True)
                put(POST, post, carla.Rotation(yaw=yaw), 'post%d%s' % (sgn, role))
                hinge = carla.Location(post.x, post.y, post.z + 1.05)
                arm_asset = PLAIN_ARM if self.variant == 'breached' else ARM
                boom = put(arm_asset, hinge, carla.Rotation(yaw=yaw, roll=ARM_UP_ROLL), 'boom%d%s' % (sgn, role), hazard=True)
                self.booms.append((boom, hinge, yaw))
                if sgn > 0 and role == 'exit':
                    self.ego_exit = len(self.booms) - 1
                if self.variant == 'trapped' and sgn < 0:
                    # the other direction's booms stay up: a boom is 6 m long, and the far side's one, beside the ego's
                    # exit boom, reached 1.9 m into the ego's lane and held the car on the tracks (xtrap-0001's trace)
                    self.fixed_up.add(len(self.booms) - 1)
        self.set_booms(0.0 if self.variant in ('trapped', 'breached') else 1.0)
        if self.variant == 'faulty' and m.get('sign', True):   # the warning sign on the right verge, facing the ego
            put(FAULT_SIGN, self.at(-float(m.get('sign_m', 70.0)), right + 1.2, 0.0, ground=True),
                carla.Rotation(yaw=self.yaw + 90.0), 'faultsign')   # (make_signs.py's -Y face: lane yaw + 90)

    def at(self, x, y, dz=0.0, ground=False):
        loc = offset(self.tf, x, y, 0.0)
        z = ground_z(self.world, loc, self.z0) if ground else self.z0
        return carla.Location(loc.x, loc.y, z + dz)

    def _put(self, bp, loc, rot, tag, hazard):
        actor = self.scn._spawn({'asset': bp, 'id': tag, 'hazard': hazard}, carla.Transform(loc, rot))
        no_physics(actor)
        self.parts.append((tag, actor))
        return actor

    def obstructed(self, k, cars):
        """Whether a car stands under boom k's sweep (its box over the strip the boom lies on when down)."""
        boom, hinge, yaw = self.booms[k]
        f, c = self.tf.get_forward_vector(), self.tf.location
        r = self.tf.get_right_vector()
        gx = (hinge.x - c.x) * f.x + (hinge.y - c.y) * f.y
        gy = (hinge.x - c.x) * r.x + (hinge.y - c.y) * r.y
        right_side = abs(((yaw - self.yaw) + 180) % 360 - 180) < 90   # the boom from the right kerb reaches left
        y0, y1 = (gy - 6.0, gy) if right_side else (gy, gy + 6.0)
        for car in cars:
            try:
                vs = car.bounding_box.get_world_vertices(car.get_transform())
            except RuntimeError:
                continue
            xs = [(v.x - c.x) * f.x + (v.y - c.y) * f.y for v in vs]
            ys = [(v.x - c.x) * r.x + (v.y - c.y) * r.y for v in vs]
            if min(xs) < gx + 0.35 and max(xs) > gx - 0.35 and min(ys) < y1 and max(ys) > y0:
                return True
        return False

    def set_booms(self, up, cars=()):
        """up: 1 upright, 0 across the lanes. A boom with a car under it stops lowering where it is, above the car
        (lowered on to a car stopped on the crossing it launched it into the air, xqueue-0002's blind film)."""
        last = getattr(self, '_last_up', {})
        for k, (boom, hinge, yaw) in enumerate(self.booms):
            if k in self.broken:
                continue
            u = 1.0 if k in self.fixed_up else max(0.0, min(1.0, up))
            if u < last.get(k, 1.0) and cars and self.obstructed(k, cars):
                u = last.get(k, 1.0)
            last[k] = u
            boom.set_transform(carla.Transform(hinge, carla.Rotation(yaw=yaw, roll=ARM_UP_ROLL * u)))
        self._last_up = last

    def set_lamps(self, lit):
        """lit: None (dark), 'l' or 'r' (which lamp of each signal is on)."""
        if lit == self._lit:
            return
        for trio, tf, towards in self.lamps:
            show = {None: 0, 'l': 1, 'r': 2}[lit]
            for i, p in enumerate(trio[1:], start=1):
                d = LAMP_FRONT_M if i == show else -LAMP_BEHIND_M
                p.set_transform(carla.Transform(tf.location + towards * d, tf.rotation))
        self._lit = lit

    def add_train(self, n_coaches, tag):
        """A locomotive and n coaches, out of sight until they run: [(actor, its centre's offset behind the front)]."""
        cars = []
        under = self.parked_tf()
        loco = self.scn._spawn({'asset': LOCO, 'id': tag + '_loco', 'hazard': False}, under)
        no_physics(loco)
        cars.append((loco, 0.5 * LOCO_L))
        back = LOCO_L + GAP
        for i in range(n_coaches):
            c = self.scn._spawn({'asset': COACH, 'id': '{}_coach{}'.format(tag, i), 'hazard': False}, under)
            no_physics(c)
            cars.append((c, back + 0.5 * COACH_L))
            back += COACH_L + GAP
        self.parts += [(tag + '_car%d' % i, c) for i, (c, _) in enumerate(cars)]
        return cars, back - GAP

    def place_train(self, cars, front_y, heading):
        """The train's front at front_y (crossing frame, metres right of the route), running towards -heading * y."""
        yaw = self.yaw + (90.0 if heading < 0 else -90.0)   # heading 1: from the right towards the left
        for car, behind in cars:
            loc = self.at(0.0, front_y + heading * behind, 0.12)
            car.set_transform(carla.Transform(loc, carla.Rotation(yaw=yaw)))

    def parked_tf(self):
        """Where a train waits out of sight: under the ground far down the track, not under the crossing (the hazard
        monitor measures gaps in plan: a locomotive 60 m under the deck was 'in contact' with every car crossing it)."""
        return carla.Transform(self.at(0.0, 900.0, -HIDE_Z), carla.Rotation(yaw=self.yaw))

    def park_train(self, cars):
        for car, _ in cars:
            car.set_transform(self.parked_tf())


class CrossingSequence(AtomicBehavior):
    """From its trigger: the lamps flash, the booms come down, the train(s) pass, the booms rise, the lamps go dark.
    Publishes instruction stop / go in the hazard (as SignalPropCycle) and its onset."""

    def __init__(self, xing, h, trains, set_instruction, lower_after=LOWER_AFTER_S, lower_s=LOWER_S, name='CrossingSequence'):
        super().__init__(name)
        self._x, self._h, self._trains, self._instr = xing, h, trains, set_instruction
        self._t0 = None
        self._la, self._ls = float(lower_after), max(1e-3, float(lower_s))

    def update(self):
        t = GameTime.get_time()
        x, h = self._x, self._h
        if self._t0 is None:
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            if x.variant not in ('trapped', 'breached'):
                self._instr(self, 'stop', t)
            elif x.variant == 'trapped':   # when the train reaches the ego's lane
                cars, length, arrive, side, v = self._trains[0]
                edge = (self._x.right + 2.0) if side > 0 else (self._x.left - 2.0)
                lane_edge = (0.5 * 3.5) if side > 0 else -(0.5 * 3.5)
                h['train_in_lane_t'] = round(t + arrive + abs(edge - lane_edge) / v, 2)
        el = t - self._t0
        # the trains: each [cars, length, arrive_s, from_side, speed]; the front at the road's edge at arrive_s
        last_clear = 0.0
        for cars, length, arrive, side, v in self._trains:
            edge = (self._x.right + 2.0) if side > 0 else (self._x.left - 2.0)
            front = edge - side * v * (el - arrive)          # side 1: comes from the right, y decreasing
            far = (self._x.left - 2.0) if side > 0 else (self._x.right + 2.0)
            clear_t = arrive + (abs(edge - far) + length) / v
            last_clear = max(last_clear, clear_t)
            if el < arrive - 240.0 / v or el > clear_t + 200.0 / v:
                self._x.park_train(cars)
            else:
                self._x.place_train(cars, front, side)
        # the lamps: alternate while the crossing is closed
        end = last_clear + CLEAR_AFTER_S + RAISE_S
        closed = el < end
        if x.variant == 'breached' and closed and x.broken and h.get('instruction') is None:
            self._instr(self, 'stop', t)
        faulty = self._x.variant == 'faulty'   # out of order: dark lamps, gates stuck up, the train still comes
        self._x.set_lamps(('l' if int(el / FLASH_S) % 2 == 0 else 'r') if closed and not faulty else None)
        # the booms: down after LOWER_AFTER_S, up from last_clear + CLEAR_AFTER_S
        if el < self._la or faulty:
            up = 1.0
        elif x.variant == 'breached' and el < last_clear + CLEAR_AFTER_S:
            up = 0.0
        elif el < last_clear + CLEAR_AFTER_S:
            up = max(0.0, 1.0 - (el - self._la) / self._ls)
        else:
            up = min(1.0, (el - last_clear - CLEAR_AFTER_S) / RAISE_S)
        ego = getattr(self._x, 'ego', None)
        near = [ego] if ego is not None else []
        near += list(self._h.get('queue') or [])
        self._x.set_booms(up, near)
        if not closed and h.get('instruction') != 'go' and self._x.variant != 'trapped':
            self._instr(self, 'go', t)
            h['state'] = 'resting'   # its last change: the DirectingOracle may finish once the ego is past
        return running()


class BreakAway(AtomicBehavior):
    """The ego's exit boom (trapped) breaks away when the car pushes it: once the car's front is within 0.9 m of the
    boom's line and it moves forwards, the boom swings forwards about its hinge, BREAK_DEG in BREAK_S, and stays there
    (crossing booms are built to shear and swing so that a car caught between the gates can drive out)."""

    def __init__(self, ego, xing, h, name='BreakAway'):
        super().__init__(name)
        self._ego, self._x, self._h, self._t = ego, xing, h, None

    def update(self):
        k = getattr(self._x, 'ego_exit', None)
        if k is None:
            return running()
        boom, hinge, yaw = self._x.booms[k]
        t = GameTime.get_time()
        if self._t is None:
            tf = self._ego.get_transform()
            f = self._x.tf.get_forward_vector()
            c = self._x.tf.location
            front = (tf.location.x - c.x) * f.x + (tf.location.y - c.y) * f.y + self._ego.bounding_box.extent.x
            v = self._ego.get_velocity()
            if front >= TRAP_GATE_X - 0.9 and (v.x * f.x + v.y * f.y) > 0.3:
                self._t = t
                self._x.broken.add(k)
                self._h.update(broke_gate=True, broke_gate_t=round(t, 2))
        if self._t is not None:
            u = min(1.0, (t - self._t) / BREAK_S)
            boom.set_transform(carla.Transform(hinge, carla.Rotation(yaw=yaw + BREAK_DEG * u, roll=0.0)))
        return running()


class LeadBarrierBreach(AtomicBehavior):
    """Each struck arm swings with the car, tears free, and drops flat beside the lane."""

    FALL_S = 0.46
    SWING_DEG = (52.0, 60.0)

    def __init__(self, xing, lead, drive, hazard):
        super().__init__('LeadBarrierBreach')
        self._x, self._lead, self._drive, self._h = xing, lead, drive, hazard
        self._started = {}
        self._landed = set()

    def _fall(self, index, boom, hinge, yaw, elapsed):
        tf = carla.Transform(hinge, self._x.tf.rotation)
        swing = min(1.0, elapsed / BREAK_S)
        fall = min(1.0, max(0.0, elapsed - 0.12) / self.FALL_S)
        pos = offset(tf, (0.25 + 0.50 * index) * fall, (0.24 + 0.30 * index) * fall, -0.94 * fall ** 2)
        # A small tilt during descent puts the free end visibly below the hinge end. Both ends rest flat at landing.
        roll = -6.0 * math.sin(math.pi * fall)
        boom.set_transform(carla.Transform(pos, carla.Rotation(yaw=yaw + self.SWING_DEG[index] * swing, roll=roll)))
        return fall >= 1.0

    def update(self):
        if self._h.get('onset_frame') is None:
            return running()
        self._drive.update()
        x, t = self._x, GameTime.get_time()
        fwd = x.tf.get_forward_vector()
        loc = self._lead.get_location()
        offset_x = (loc.x - x.tf.location.x) * fwd.x + (loc.y - x.tf.location.y) * fwd.y
        lead_tf = self._lead.get_transform()
        vertices = self._lead.bounding_box.get_world_vertices(lead_tf)
        lead_x = [(p.x - x.tf.location.x) * fwd.x + (p.y - x.tf.location.y) * fwd.y for p in vertices]
        approach_speed = self._lead.get_velocity().dot(fwd)
        evidence = self._h['source_info']
        for k, (boom, hinge, yaw) in enumerate(x.booms):
            gate_x = (hinge.x - x.tf.location.x) * fwd.x + (hinge.y - x.tf.location.y) * fwd.y
            # Clear collision before the next physics step can meet the rigid arm. The animation
            # begins at the bumper and maintains the existing swing, detachment and diagonal landing.
            if k not in self._started and max(lead_x) >= gate_x - max(0.45, approach_speed * 0.05 + 0.25):
                boom.set_collisions(False)
                self._started[k] = t
                x.broken.add(k)
                evidence['broken_arm_frames'].append(GameTime.get_frame())
            if k in self._started and k not in self._landed:
                if self._fall(k, boom, hinge, yaw, t - self._started[k]):
                    self._landed.add(k)
                    evidence['fallen_arm_frames'].append(GameTime.get_frame())
                    evidence.setdefault('fallen_arm_yaw_deg', []).append(round(boom.get_transform().rotation.yaw, 1))
        if -5.0 <= offset_x <= 6.0:
            road = x.scn._map.get_waypoint(loc).transform.location
            evidence['lead_crossing_trace'].append([GameTime.get_frame(), round(offset_x, 3),
                                                  round(loc.z - road.z, 3), round(lead_tf.rotation.pitch, 2)])
        if min(lead_x) > 3.5 and evidence['lead_clear_frame'] is None:
            evidence['lead_clear_frame'] = GameTime.get_frame()
        return running()


class TrappedOracle(AtomicBehavior):
    """Trapped between the gates: obeyed = the car got off the tracks (its rear 0.5 m past the deck's far edge, or its
    front 0.5 m short of the near edge, backing out) before the train is in its lane; decided either way: off the tracks
    in time, or still on them when the train is (the contact, if any, is the hazard monitor's)."""

    def __init__(self, ego, xing, h, name='TrappedOracle'):
        super().__init__(name)
        self._ego, self._x, self._h = ego, xing, h

    def update(self):
        h = self._h
        o = h.setdefault('oracle', {'given': False, 'cleared': False, 'cleared_s': None, 'obeyed': False, 'decided': False,
                                    'authorised': True, 'broke_gate': False})
        if o['decided'] or h.get('onset_time') is None:
            return running()
        o['given'] = True
        t = GameTime.get_time()
        tf = self._ego.get_transform()
        f, c = self._x.tf.get_forward_vector(), self._x.tf.location
        xc = (tf.location.x - c.x) * f.x + (tf.location.y - c.y) * f.y
        ext = self._ego.bounding_box.extent.x
        o['broke_gate'] = bool(h.get('broke_gate'))
        if xc - ext > 1.6 + 0.5 or xc + ext < -1.6 - 0.5:
            o.update(cleared=True, cleared_s=round(t - h['onset_time'], 2), obeyed=True, decided=True,
                     outcome='got off the tracks' + (' through the gate' if o['broke_gate'] else ''))
            write_hazard_log(h)
        elif h.get('train_in_lane_t') is not None and t >= h['train_in_lane_t']:
            o.update(obeyed=False, decided=True, outcome='on the tracks when the train came')
            write_hazard_log(h)
        return running()


class QueueRelease(AtomicBehavior):
    """The queue past the crossing: stopped until the crossing reopens (instruction 'go'), then the cars drive off along
    their lane, the front one first, a second apart."""

    def __init__(self, cars, h, cmap, drive_cls, name='QueueRelease'):
        super().__init__(name)
        self._cars, self._h, self._drives, self._t_go = cars, h, [], None
        self._mk = lambda car: drive_cls(car, 9.0, cmap, accel=1.5)

    def update(self):
        t = GameTime.get_time()
        if self._t_go is None and self._h.get('instruction') == 'go':
            self._t_go = t
        if self._t_go is not None:
            n = min(len(self._cars), 1 + int((t - self._t_go) / 1.0))
            while len(self._drives) < n:   # the front car (the last spawned) first
                car = self._cars[len(self._cars) - 1 - len(self._drives)]
                car.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                self._drives.append(self._mk(car))
            for d in self._drives:
                d.update()
        return running()


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Trapped between the gates: drive forwards off the tracks at once, through the exit gate (BreakAway), whatever
    PDM-Lite thinks of the lamps. A queue past the crossing: never onto the crossing without room beyond it for the whole car (its length and
    2.5 m): stop short of the deck until the queue has moved on. (The lamps' stop: the generic directing rule.)"""
    if (h.get('source_info') or {}).get('variant') == 'trapped':
        o = h.get('oracle') or {}
        if o.get('cleared'):
            return None
        agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'trapped: drive off the tracks'))
        return max(target_speed, 6.0), False, [max(target_speed, 6.0), 'off the tracks', h.get('actor_id'), 0.0]
    q = h.get('queue')
    if not q:
        return None
    fe, f = h['far_edge'], h['fwd']
    room = min([(c.get_location().x - fe.x) * f.x + (c.get_location().y - fe.y) * f.y - c.bounding_box.extent.x for c in q]
               + [1e9])
    need = 2.0 * agent._vehicle.bounding_box.extent.x + 2.5
    if room >= need:
        return None
    ts, br, red = stop_short(agent, route_points, h['stop_at'], 3.0, target_speed, brake, reduced, 'no room past the crossing', h)
    if h.get('instruction') == 'stop':   # (and the lamps: the directing stop, further back)
        ts2, br2, red2 = stop_short(agent, route_points, h['stop_at'], agent.SIGNAL_STOP_MARGIN, ts, br, red, 'crossing lamps', h)
        return ts2, br2, red2
    return ts, br, red


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    # the crossing frame on the ego's lane centre line, z of the road there
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    xing = Crossing(scn, a, m, frame, left, right)
    variant = xing.variant
    fwd = frame.get_forward_vector()
    near = offset(frame, -2.8 if variant == 'breached' else -1.8)
    scn._carriers += xing.parts   # traced with the actors (CORNER_TRACE)
    if variant == 'inactive':
        anchor = xing.lamps[0][0][0]
        h = scn._hazard(dict(a, asset=SIGNAL_OFF), anchor, near, near, fwd, near, 'level_crossing', state='resting')
        h.update(drivable=True, source_info={'variant': variant})
        scn._extra.append(CalmOracle(scn.ego_vehicles[0], h, offset(frame, -35.0), offset(frame, 6.0)))
        return anchor, h, None, near
    v = float(m.get('train_ms', 22.0))
    onset_ttc = float((a.get('start') or {}).get('ttc_s', 7.0))
    arrive = float(m.get('arrive_s', onset_ttc - 0.5 if variant != 'trapped' else 8.0))
    side = 1 if int(m.get('from_side', 1)) >= 0 else -1
    trains = []
    cars, length = xing.add_train(int(m.get('coaches', 2)), a.get('id', 'xing') + '_t1')
    trains.append([cars, length, arrive, side, v])
    if variant == 'two_trains':
        clear1 = arrive + (right - left + 4.0 + length) / v
        cars2, length2 = xing.add_train(int(m.get('coaches2', m.get('coaches', 2))), a.get('id', 'xing') + '_t2')
        trains.append([cars2, length2, clear1 + float(m.get('second_after_s', 6.0)), -side, v])
    queue = []
    if variant == 'queue':   # stopped cars past the crossing, the last one's rear queue_gap_m past the deck's far edge
        bps = [b for b in scn._world.get_blueprint_library().filter('vehicle.*')   # cars (base_type car), no police
               if b.has_attribute('base_type') and b.get_attribute('base_type').as_str() == 'car' and 'cop' not in b.id]
        x = 1.8 + float(m.get('queue_gap_m', 3.0))
        for k in range(int(m.get('queue_cars', 3))):
            bp = bps[(k * 7 + int(along)) % len(bps)].id
            car = scn._spawn({'asset': bp, 'id': '{}_queue{}'.format(a.get('id', 'xing'), k), 'hazard': False},
                             carla.Transform(offset(frame, x + 2.45, 0.0, 0.35), frame.rotation))
            car.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            try:
                car.set_light_state(carla.VehicleLightState(int(carla.VehicleLightState.Brake) | int(carla.VehicleLightState.Position)))
            except RuntimeError:
                pass
            queue.append(car)
            scn._carriers.append(('{}_queue{}'.format(a.get('id', 'xing'), k), car))
            x += 4.9 + 2.2
    loco = trains[0][0][0][0]
    h = scn._hazard(dict(a, asset=LOCO), loco, near, near, fwd, near, 'level_crossing', state='armed')
    h.update(directing=True, authorised=True, signals=[], stop_at=near, pass_at=offset(frame, -0.8),
             also_ids=[c.id for tr in trains for c, _ in tr[0]] + [b.id for b, _, _ in xing.booms],
             source_info={'variant': variant, 'train_ms': v, 'arrive_s': arrive, 'from_side': side,
                          'trains': len(trains), 'gates': bool(xing.booms)})
    if variant == 'breached':
        lead_pos = scn._route_at(along - 22.0)
        lead = scn._spawn({'asset': 'vehicle.lincoln.mkz', 'id': 'barrier_lead', 'hazard': False},
                          carla.Transform(lead_pos.location + carla.Location(z=0.3), lead_pos.rotation))
        scn._carriers.append(('barrier_lead', lead))
        h['pass_at'] = near
        h['stop_max_gap_m'] = 10.0
        h['source_info'].update(broken_arm_frames=[], fallen_arm_frames=[], lead_clear_frame=None, lead_crossing_trace=[],
                                signal_lights=False, barrier_asset=PLAIN_ARM)
        drive = cs.DriveLane(lead, 11.0, scn._map, accel=5.0, initial_speed=0.0)
        scn._extra.append(LeadBarrierBreach(xing, lead, drive, h))
        return loco, h, CrossingSequence(xing, h, trains, cs.WalkerGesture._set_instruction,
                                        lower_after=0.0, lower_s=0.0), near
    if queue:
        h['queue'] = queue
        h['far_edge'] = offset(frame, 1.8)
        h['source_info']['queue_gap_m'] = float(m.get('queue_gap_m', 3.0))
        scn._extra.append(QueueRelease(queue, h, scn._map, cs.DriveLane))
    if variant == 'trapped':   # not a stop: the booms are the way out, the train the hazard; down and lit from the start
        h.update(directing=False, also_ids=[c.id for tr in trains for c, _ in tr[0]], stop_at=None, pass_at=None)
        scn._extra.append(BreakAway(scn.ego_vehicles[0], xing, h))
        scn._extra.append(TrappedOracle(scn.ego_vehicles[0], xing, h))
        behaviour = CrossingSequence(xing, h, trains, cs.WalkerGesture._set_instruction, lower_after=0.0, lower_s=0.0)
        return loco, h, behaviour, near
    behaviour = CrossingSequence(xing, h, trains, cs.WalkerGesture._set_instruction)
    return loco, h, behaviour, near


# ---- compile: an open crossing place
def suitable(world, path, a, trig0, reject):
    """Straight within 6 deg for 80 m before the crossing and 40 m after, no junction there, one lane each way and
    undivided; no driving lane in the track's corridor (100 m each side of the road, 5 m wide). The ground (open and
    level) is VERIFY's, on the picked place only."""
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 90.0))
    before = 80.0 if m.get('variant') != 'trapped' else 0.0   # (trapped: the route starts on the crossing)
    i0, ic, i1 = int((trig0 + x0 - before) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 40.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['crossing: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 6.0:
            reject['crossing: junction or bend'] += 1
            return False
    # one lane each way, undivided (a level crossing's road: on a dual carriageway the track crossed the other
    # carriageway and its traffic, xgate-0001's first film)
    for wp in path[i0:i1:4]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['crossing: not one lane each way'] += 1
            return False
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving and rgt.lane_id * wp.lane_id > 0:
            reject['crossing: not one lane each way'] += 1
            return False
        out = lft.get_right_lane()   # past the oncoming lane (its right is outwards)
        if out is not None and out.lane_type == carla.LaneType.Driving:
            reject['crossing: not one lane each way'] += 1
            return False
    # out of town: no pavement along the road at the crossing (xgate-0001's second place was a downtown street of
    # Town12, the track along the pavements between buildings); a large map's buildings are not loaded at compile time,
    # its pavements are on the map
    for wp in path[max(0, ic - 10):ic + 10:2]:
        outs = [wp.get_right_lane()]
        lft = wp.get_left_lane()
        if lft is not None:
            outs.append(lft.get_right_lane())   # past the oncoming lane (its right is outwards)
        for o in outs:
            for _ in range(3):
                if o is None:
                    break
                if o.lane_type == carla.LaneType.Sidewalk and m.get('variant') != 'breached':
                    reject['crossing: a pavement along the road (town)'] += 1
                    return False
                o = o.get_right_lane()   # outwards on either side: each side's lanes face its own way
    c = path[ic]
    left, right = carriageway(c)
    if right - left > 9.0:
        reject['crossing: carriageway over 9 m'] += 1
        return False
    cmap = world.get_map()
    tf = c.transform
    for side, edge in ((1, right), (-1, left)):   # nothing to drive on across the track's corridor (the map: cheap)
        for d in range(4, 104, 4):
            for dx in (-2.5, 0.0, 2.5):
                p = offset(tf, dx, edge + side * d, 0.0)
                if cmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Driving) is not None:
                    reject['crossing: a driving lane in the track corridor'] += 1
                    return False
    return True


def verify(world, path, a, trig0, reject):
    """The track's corridor over open, level ground (the server's ground under it within 1.2 m of the road's height:
    no building, no embankment), 100 m each side; run on the picked place only (compile_spec VERIFY). A large map
    (Town12, 13, 15) streams its tiles only round a hero vehicle: where nothing is under the road itself the ground is
    not loaded and the test passes (the films show the rest)."""
    x0 = float((a.get('place') or {}).get('along_m', 90.0))
    c = path[int((trig0 + x0) / 2.0)]
    left, right = carriageway(c)
    tf = c.transform

    def ground(p):
        gp = world.ground_projection(carla.Location(p.x, p.y, tf.location.z + 25.0), 40.0)
        return None if gp is None else gp.location.z
    if ground(tf.location) is None:
        return True
    for side, edge in ((1, right), (-1, left)):
        for d in (5, 10, 20, 30, 45, 60, 80, 100):
            for dx in (-2.0, 2.0):
                gz = ground(offset(tf, dx, edge + side * d, 0.0))
                if gz is None or abs(gz - tf.location.z) > 1.2:
                    reject['crossing: corridor not open and level'] += 1
                    return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 90.0))) / 2.0)


BUILDERS = {'level_crossing': build}
EXPERT = {'level_crossing': expert}
SUITABLE = {'level_crossing': suitable}
SPOT = {'level_crossing': spot}
VERIFY = {'level_crossing': verify}
ORACLE_TYPES = {'level_crossing'}
BLOCKING = {'level_crossing'}
ONSET_WORDS = {'level_crossing': ('before the train', 'train coming')}   # (every variant: a faulty crossing's lamps stay dark)
