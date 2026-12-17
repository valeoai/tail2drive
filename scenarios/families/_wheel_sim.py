"""The runaway truck wheel's motion (scenarios/families/wheel.py), precomputed: pure Python, no CARLA, so that the
compiler, the tests and the runtime share it.

Road frame: x along the ego's road (the ego drives +x), l lateral (+ to the ego's right), z up from the road. The ground
across the road is a step profile [(l_from, l_to, z)] (measured by ray casts: a raised median, the kerbs), the same
all along (a straight road). The wheel (a dual pair, rolling radius R, width W) leaves the oncoming truck's hub at
(x0, l0) rolling at the truck's speed v0 towards -x. Every DT:

  - leaving the hub: it turns out to theta0 off the truck's way over POP_S and pops up (hop_vz: the hub drops away)
  - rolling: it turns towards its lean as a leaning wheel does (yaw rate g tan(lean) / v, no tighter than R_MIN), its
    lean drifting up with a wobble (WOB_HZ, the amplitude growing as it slows), its centre at R cos(lean) + W/2
    sin|lean| above the ground (on the tread's edge), rolling resistance A_ROLL; its spin exactly the distance rolled
    over R (in the air it keeps its rate)
  - hops: ballistic, landing with restitution E_HOP on the vertical speed and LAND_LOSS of the horizontal speed lost,
    until the rebound is under 0.6 m/s
  - a kerb up (its leading side reaches a step up): it is thrown up (KERB_HOP x its speed across the kerb), loses
    KERB_LOSS of its speed and its wobble grows; a step down: it drops off it
  - once over a raised median (down its far kerb) it scrubs: wobbling hard, decelerating at A_SCRUB, its lean growing
    at SCRUB_DRIFT; once slow (FALL_V) or leaning past FALL_LEAN it topples about its tread's edge
    (lean'' = g / L_TOPPLE sin(lean)) onto its side, bounces on it and lies flat, still
  - a wall of a kerb high on its way (a raised edge it meets nearly square, over KERB_WALL): not modelled, the profile
    of the place is checked at compile time (wheel.verify)

Returns samples (t, x, l, z, heading_deg, lean_deg, spin_deg) every OUT_DT (heading in the road frame: 0 = +x, 90 =
+l, the truck's way 180; lean + towards +l; the body's heading and lean shown turn at most YAW_MAX / LEAN_MAX deg/s), and
the phase marks."""
import math

G = 9.81
R, W = 0.52, 0.62
DT, OUT_DT = 0.005, 0.05
A_ROLL, A_SCRUB = 0.25, 2.0
E_HOP, LAND_LOSS = 0.62, 0.04
KERB_HOP, KERB_LOSS = 0.75, 0.12
WOB_HZ = 1.4
FALL_LEAN, FALL_V = 22.0, 2.6
SCRUB_DRIFT = 7.0
L_TOPPLE = 0.62
FALL_DECEL = 9.0      # the horizontal speed lost as it topples onto its side (the tread scrubs, then the side)
POP_S = 0.4
YAW_MAX, LEAN_MAX = 160.0, 120.0
R_MIN = 9.0            # the tightest turn it rolls (m): a heavy dual pair


def ground_at(profile, l):
    for a, b, z in profile:
        if a <= l < b:
            return z
    return 0.0


def simulate(x0, l0, v0, profile=(), theta0=5.0, lean0=2.0, lean_rate=2.2, hop_vz=3.0, wob0=1.5, t_max=25.0,
             spin0=0.0):
    """theta0 is reached over POP_S (it leaves the hub along the truck); lean0 and spin0 (deg) carry on from the hub."""
    t, x, l = 0.0, x0, l0
    zg = ground_at(profile, l)
    z = zg + R
    v, th = v0, 0.0                           # th: heading off -x towards +l
    lean, spin = math.radians(lean0), math.radians(spin0)
    pop = math.radians(theta0)
    vz, air = hop_vz, True
    phase = 'roll'
    drift = math.radians(lean_rate)
    wob_a = math.radians(wob0)
    base = lean
    raised = False
    marks = {'t_kerbs': [], 't_scrub': None, 't_fall': None, 't_flat': None}
    fall_w, bounces = 0.0, 0
    cx = cl = None
    out, next_out = [], 0.0
    th_b, lean_b = th, lean
    spin_rate = v / R
    t_flat = None
    while t < t_max:
        if phase in ('roll', 'scrub'):
            base += drift * DT
            amp = wob_a * (1.0 + 2.0 * max(0.0, 1.0 - v / max(v0, 0.1)))
            lean = base + amp * math.sin(2.0 * math.pi * WOB_HZ * t)
            zc = R * math.cos(lean) + 0.5 * W * abs(math.sin(lean))
            if air:
                vz -= G * DT
                z += vz * DT
                if z <= zg + zc and vz < 0.0:
                    z = zg + zc
                    vz = -vz * E_HOP
                    v *= 1.0 - LAND_LOSS
                    if vz < 0.6:
                        air, vz = False, 0.0
            else:
                v = max(0.0, v - (A_SCRUB if phase == 'scrub' else A_ROLL) * DT)
                if v > 0.3:
                    cap = v / R_MIN
                    th += max(-cap, min(cap, G * math.tan(lean) / v)) * DT
                z = zg + zc
            spin_rate = v / R if not air else spin_rate
            spin += spin_rate * DT
            if t < POP_S:
                th += pop * math.pi / (2.0 * POP_S) * math.sin(math.pi * t / POP_S) * DT
            x += -v * math.cos(th) * DT
            l += v * math.sin(th) * DT
            # the ground under it: a kerb up meets its leading side, a step down is under all of it
            sg = 1.0 if math.sin(th) >= 0.0 else -1.0
            lead, trail = ground_at(profile, l + sg * 0.5 * W), ground_at(profile, l - sg * 0.5 * W)
            if lead > zg + 0.05:
                vl = abs(v * math.sin(th))
                zg = lead
                air, vz = True, max(vz, KERB_HOP * vl + 0.6)
                v *= 1.0 - KERB_LOSS
                wob_a *= 1.6
                base += math.radians(4.0)
                raised = True
                marks['t_kerbs'].append(round(t, 2))
            elif lead < zg - 0.05 and trail < zg - 0.05:
                zg = max(lead, trail)
                if not air:
                    air, vz = True, 0.0
                marks['t_kerbs'].append(round(t, 2))
                if raised and phase == 'roll':
                    phase, drift, marks['t_scrub'] = 'scrub', math.radians(SCRUB_DRIFT), round(t, 2)
            if phase == 'scrub' and not air and (abs(lean) > math.radians(FALL_LEAN) or v < FALL_V):
                phase, marks['t_fall'] = 'fall', round(t, 2)
                fall_w = 0.8 if lean > 0 else -0.8
                s = 1.0 if lean > 0 else -1.0
                off = 0.5 * W * math.cos(abs(lean)) - R * math.sin(abs(lean))
                cx, cl = x, l + s * off
        elif phase == 'fall':
            s = 1.0 if lean > 0 else -1.0
            fall_w += s * G / L_TOPPLE * math.sin(abs(lean)) * DT
            lean += fall_w * DT
            v = max(0.0, v - FALL_DECEL * DT)
            spin += v / R * DT
            cx += -v * math.cos(th) * DT
            cl += v * math.sin(th) * DT
            if abs(lean) >= math.pi / 2:
                lean = s * math.pi / 2
                bounces += 1
                fall_w = -fall_w * 0.3
                if bounces >= 3 or abs(fall_w) < 0.25:
                    phase, t_flat, fall_w = 'flat', t, 0.0
                    marks['t_flat'] = round(t, 2)
            a = abs(lean)
            off = 0.5 * W * math.cos(a) - R * math.sin(a)
            x, l = cx, cl - s * off
            z = zg + R * math.cos(a) + 0.5 * W * math.sin(a)
        elif t - t_flat > 0.6:
            break
        ym, lm = math.radians(YAW_MAX) * DT, math.radians(LEAN_MAX) * DT
        th_b += max(-ym, min(ym, th - th_b))
        lean_b = lean if phase in ('fall', 'flat') else lean_b + max(-lm, min(lm, lean - lean_b))
        if t >= next_out - 1e-9:
            out.append((round(t, 3), x, l, z, 180.0 - math.degrees(th_b), math.degrees(lean_b), math.degrees(spin)))
            next_out += OUT_DT
        t += DT
    out.append((round(t, 3), x, l, z, 180.0 - math.degrees(th_b), math.degrees(lean_b), math.degrees(spin)))
    return out, marks


def plan(x0, l0, v0, profile, target_l=0.0, lean0=0.0, spin0=0.0):
    """The run that comes to lie nearest target_l (the ego lane's centre), over a grid of the launch angle and the lean's
    drift (the wobble makes the outcome jump about: no bisection): (samples, marks, (theta0, lean_rate))."""
    best = None
    for th in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        for lr in (1.0, 1.6, 2.2, 2.8, 3.5):
            tr, mk = simulate(x0, l0, v0, profile, theta0=th, lean_rate=lr, lean0=lean0, spin0=spin0)
            if mk['t_flat'] is None:
                continue
            score = abs(tr[-1][2] - target_l) + 0.05 * abs(th - 4.5) + 0.1 * abs(lr - 2.2)
            if best is None or score < best[0] - 1e-6:
                best = (score, tr, mk, (th, lr))
    return best[1], best[2], best[3]


def axes(heading_deg, lean_deg, spin_deg):
    """The wheel's body axes in the road frame (x, l, z), CARLA's convention (forward, right = the axle, up): the
    heading turned, leaned about it (+ the top to the heading's right), spun about the axle (+ the top forward)."""
    h = math.radians(heading_deg)
    hx, hl = math.cos(h), math.sin(h)
    rx, rl = -hl, hx                          # the heading's right (CARLA: right = (-sin yaw, cos yaw))
    lam, ph = math.radians(lean_deg), math.radians(spin_deg)
    u = (math.sin(lam) * rx, math.sin(lam) * rl, math.cos(lam))
    a = (math.cos(lam) * rx, math.cos(lam) * rl, -math.sin(lam))
    hv = (hx, hl, 0.0)
    f = tuple(math.cos(ph) * hv[i] - math.sin(ph) * u[i] for i in range(3))
    up = tuple(math.sin(ph) * hv[i] + math.cos(ph) * u[i] for i in range(3))
    return f, a, up


def euler(f, r, u):
    """(pitch, yaw, roll) degrees of a CARLA rotation with these forward, right and up vectors (world)."""
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, f[2]))))
    yaw = math.degrees(math.atan2(f[1], f[0]))
    roll = math.degrees(math.atan2(-r[2], u[2]))
    return pitch, yaw, roll


if __name__ == '__main__':
    import sys
    v0 = float(sys.argv[1]) if len(sys.argv) > 1 else 11.0
    prof = [(-9.25, -5.75, 0.152), (4.85, 30.0, 0.152)]
    tr, marks, prm = plan(0.0, float(sys.argv[2]) if len(sys.argv) > 2 else -10.57, v0, prof)
    print(prm)
    print(marks)
    for s in tr[::5]:
        print('t {:5.2f} x {:7.2f} l {:6.2f} z {:5.2f} hd {:6.1f} lean {:6.1f} spin {:8.0f}'.format(*s))
