"""3D Badminton Shuttlecock Aerodynamics, Court Geometry, and Inverse Solver.

Implements the standard quadratic drag ODE for a badminton shuttlecock:

    dv/dt = g - (g / v_T^2) * |v| * v

where:
    - g   = (0, 0, -g_mag) is gravitational acceleration (default 9.80665 m/s^2)
    - v_T = terminal velocity of the shuttlecock (default 6.8 m/s for BWF-spec
            feathered shuttlecocks at sea level; typically 6.5 - 7.0 m/s)

Coordinate system (right-handed, court-centered):
    - Origin (0, 0, 0): floor at the center of the court directly under the net.
    - x-axis: lateral width across the court (singles: [-2.59, +2.59] m;
              doubles / net posts: [-3.05, +3.05] m).
    - y-axis: longitudinal length along the court ([-6.70, +6.70] m; net at y=0).
              Near half is y < 0; far half is y > 0.
    - z-axis: vertical height above the court floor (z >= 0 m).

Zero external dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

Vec3 = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# Vector helpers (pure Python, zero dependencies)
# ---------------------------------------------------------------------------

def vec_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def vec_dist(a: Vec3, b: Vec3) -> float:
    return vec_norm(vec_sub(a, b))


# ---------------------------------------------------------------------------
# Physical parameters & BWF Court Geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShuttlePhysicsParams:
    """Physical parameters for shuttlecock aerodynamic simulation."""

    terminal_velocity: float = 6.8  # v_T in m/s (standard feathered shuttle ~6.8 m/s)
    gravity: float = 9.80665        # m/s^2
    wind: Vec3 = (0.0, 0.0, 0.0)    # ambient hall drift velocity in m/s

    @property
    def drag_coeff(self) -> float:
        """Quadratic drag coefficient k = g / v_T^2 (1/m)."""
        if self.terminal_velocity <= 0.0:
            raise ValueError("terminal_velocity must be positive.")
        return self.gravity / (self.terminal_velocity ** 2)

    @property
    def characteristic_length(self) -> float:
        """Aerodynamic decay length L = v_T^2 / g (m), ~4.71 m for v_T=6.8 m/s."""
        return (self.terminal_velocity ** 2) / self.gravity


@dataclass(frozen=True)
class BWFSinglesCourt:
    """Standard BWF singles court and net geometry (all units in meters)."""

    length: float = 13.40               # full court length (y in [-6.70, +6.70])
    singles_width: float = 5.18         # singles width (x in [-2.59, +2.59])
    doubles_width: float = 6.10         # doubles width / net post span (x in [-3.05, +3.05])
    net_height_center: float = 1.524    # 5 ft at center (x = 0)
    net_height_post: float = 1.550      # 5 ft 1 in at doubles sidelines (|x| = 3.05)
    short_service_line: float = 1.98    # distance from net
    doubles_long_service_line: float = 5.94  # 0.76 m inside back boundary
    line_width: float = 0.04            # 40 mm painted line (part of in-bounds area)

    @property
    def half_length(self) -> float:
        return self.length * 0.5

    @property
    def singles_half_width(self) -> float:
        return self.singles_width * 0.5

    @property
    def post_half_width(self) -> float:
        return self.doubles_width * 0.5

    def net_height_at(self, x: float) -> float:
        """Interpolated top-of-net height at lateral coordinate x (parabolic sag)."""
        ratio = min(abs(x) / self.post_half_width, 1.0)
        return self.net_height_center + (self.net_height_post - self.net_height_center) * (ratio * ratio)

    def is_in_singles_bounds(self, x: float, y: float, margin: float = 0.0) -> bool:
        """Return True if (x, y) is within singles court boundaries."""
        return (
            abs(x) <= self.singles_half_width + margin
            and abs(y) <= self.half_length + margin
        )

    def court_side(self, y: float) -> str:
        """Return 'near' (y < 0), 'far' (y > 0), or 'net' (y == 0)."""
        if y < 0.0:
            return "near"
        if y > 0.0:
            return "far"
        return "net"


# ---------------------------------------------------------------------------
# Trajectory data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrajectoryPoint:
    t: float
    pos: Vec3
    vel: Vec3


@dataclass(frozen=True)
class NetCrossing:
    """Details of the shuttlecock crossing the net plane (y = 0)."""

    t: float
    x: float
    z: float
    net_height: float
    clearance: float           # z - net_height (negative => below top tape)
    within_net_span: bool      # |x| <= post_half_width
    hit_net: bool              # True if shuttle collided with net


@dataclass(frozen=True)
class TrajectoryResult:
    """Full result of a simulated shuttlecock flight."""

    points: List[TrajectoryPoint]
    landing_pos: Optional[Vec3]
    landing_time: Optional[float]
    net_crossing: Optional[NetCrossing]
    apex_pos: Vec3
    apex_time: float
    hit_net: bool
    in_singles_bounds: bool
    crossed_to_opponent_court: bool
    termination_reason: str    # 'ground', 'net_collision', 'max_time'


@dataclass(frozen=True)
class InverseSolveResult:
    """Result of inverse velocity estimation from hit and landing coordinates."""

    initial_velocity: Vec3
    speed: float
    elevation_deg: float
    azimuth_deg: float
    flight_time: float
    position_error: float
    converged: bool
    iterations: int
    trajectory: TrajectoryResult


# ---------------------------------------------------------------------------
# Core Aerodynamics ODE & RK4 Integrator
# ---------------------------------------------------------------------------

def shuttle_acceleration(vel: Vec3, params: ShuttlePhysicsParams) -> Vec3:
    """Compute 3D acceleration dv/dt = g - (g / v_T^2) * |v_rel| * v_rel."""
    v_rel = vec_sub(vel, params.wind)
    speed = vec_norm(v_rel)
    k = params.drag_coeff
    ax = -k * speed * v_rel[0]
    ay = -k * speed * v_rel[1]
    az = -params.gravity - k * speed * v_rel[2]
    return (ax, ay, az)


def rk4_step(
    pos: Vec3,
    vel: Vec3,
    dt: float,
    params: ShuttlePhysicsParams,
) -> Tuple[Vec3, Vec3]:
    """Advance (pos, vel) by one classical 4th-order Runge-Kutta step."""
    k1_p = vel
    k1_v = shuttle_acceleration(vel, params)

    v2 = vec_add(vel, vec_scale(k1_v, 0.5 * dt))
    k2_p = v2
    k2_v = shuttle_acceleration(v2, params)

    v3 = vec_add(vel, vec_scale(k2_v, 0.5 * dt))
    k3_p = v3
    k3_v = shuttle_acceleration(v3, params)

    v4 = vec_add(vel, vec_scale(k3_v, dt))
    k4_p = v4
    k4_v = shuttle_acceleration(v4, params)

    dp = (
        (k1_p[0] + 2.0 * k2_p[0] + 2.0 * k3_p[0] + k4_p[0]) * (dt / 6.0),
        (k1_p[1] + 2.0 * k2_p[1] + 2.0 * k3_p[1] + k4_p[1]) * (dt / 6.0),
        (k1_p[2] + 2.0 * k2_p[2] + 2.0 * k3_p[2] + k4_p[2]) * (dt / 6.0),
    )
    dv = (
        (k1_v[0] + 2.0 * k2_v[0] + 2.0 * k3_v[0] + k4_v[0]) * (dt / 6.0),
        (k1_v[1] + 2.0 * k2_v[1] + 2.0 * k3_v[1] + k4_v[1]) * (dt / 6.0),
        (k1_v[2] + 2.0 * k2_v[2] + 2.0 * k3_v[2] + k4_v[2]) * (dt / 6.0),
    )
    return vec_add(pos, dp), vec_add(vel, dv)


def integrate_to_time(
    pos0: Vec3,
    vel0: Vec3,
    duration: float,
    params: ShuttlePhysicsParams = ShuttlePhysicsParams(),
    dt: float = 0.002,
) -> Tuple[Vec3, Vec3]:
    """Integrate shuttlecock state without collision stops for exact duration T."""
    if duration < 0.0:
        raise ValueError("duration must be non-negative.")
    pos, vel = pos0, vel0
    t = 0.0
    while t < duration - 1e-12:
        step = min(dt, duration - t)
        pos, vel = rk4_step(pos, vel, step, params)
        t += step
    return pos, vel


def simulate_trajectory(
    pos0: Vec3,
    vel0: Vec3,
    params: ShuttlePhysicsParams = ShuttlePhysicsParams(),
    court: BWFSinglesCourt = BWFSinglesCourt(),
    dt: float = 0.002,
    max_time: float = 5.0,
    stop_on_net: bool = True,
    stop_on_ground: bool = True,
    net_clearance_margin: float = 0.0,
) -> TrajectoryResult:
    """Simulate a 3D shuttlecock trajectory with RK4 and BWF court/net checks.

    Args:
        pos0: Initial 3D hit coordinates (x, y, z) in meters.
        vel0: Initial 3D velocity (vx, vy, vz) in m/s.
        params: Aerodynamic parameters (terminal velocity, gravity, wind).
        court: BWF singles court & net geometry.
        dt: RK4 integration time step in seconds (default 2 ms).
        max_time: Safety cutoff time in seconds.
        stop_on_net: If True, terminate simulation when shuttle hits the net.
        stop_on_ground: If True, terminate when shuttle reaches z <= 0.
        net_clearance_margin: Optional shuttle radius / safety buffer (m).

    Returns:
        TrajectoryResult with sampled points, net crossing info, and court status.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive.")

    points: List[TrajectoryPoint] = [TrajectoryPoint(0.0, pos0, vel0)]
    pos, vel = pos0, vel0
    t = 0.0

    apex_pos = pos0
    apex_time = 0.0
    net_crossing: Optional[NetCrossing] = None
    hit_net = False
    landing_pos: Optional[Vec3] = None
    landing_time: Optional[float] = None
    termination_reason = "max_time"

    start_side = court.court_side(pos0[1])

    while t < max_time:
        next_pos, next_vel = rk4_step(pos, vel, dt, params)
        next_t = t + dt

        # Track apex
        if next_pos[2] > apex_pos[2]:
            apex_pos = next_pos
            apex_time = next_t

        # Detect net plane crossing (y = 0)
        if net_crossing is None and (
            (pos[1] < 0.0 <= next_pos[1]) or (pos[1] > 0.0 >= next_pos[1])
        ):
            dy = next_pos[1] - pos[1]
            alpha = -pos[1] / dy if abs(dy) > 1e-12 else 0.0
            t_net = t + alpha * dt
            x_net = pos[0] + alpha * (next_pos[0] - pos[0])
            z_net = pos[2] + alpha * (next_pos[2] - pos[2])
            v_net = vec_add(vel, vec_scale(vec_sub(next_vel, vel), alpha))

            h_net = court.net_height_at(x_net)
            clearance = z_net - h_net
            within_span = abs(x_net) <= court.post_half_width
            collided = within_span and (clearance < net_clearance_margin)

            net_crossing = NetCrossing(
                t=t_net,
                x=x_net,
                z=z_net,
                net_height=h_net,
                clearance=clearance,
                within_net_span=within_span,
                hit_net=collided,
            )
            if collided:
                hit_net = True
                if stop_on_net:
                    points.append(TrajectoryPoint(t_net, (x_net, 0.0, max(z_net, 0.0)), v_net))
                    termination_reason = "net_collision"
                    break

        # Detect ground impact (z <= 0)
        if stop_on_ground and next_pos[2] <= 0.0 and pos[2] >= 0.0:
            dz = pos[2] - next_pos[2]
            alpha = pos[2] / dz if dz > 1e-12 else 1.0
            t_land = t + alpha * dt
            x_land = pos[0] + alpha * (next_pos[0] - pos[0])
            y_land = pos[1] + alpha * (next_pos[1] - pos[1])
            v_land = vec_add(vel, vec_scale(vec_sub(next_vel, vel), alpha))

            landing_pos = (x_land, y_land, 0.0)
            landing_time = t_land
            points.append(TrajectoryPoint(t_land, landing_pos, v_land))
            termination_reason = "ground"
            break

        points.append(TrajectoryPoint(next_t, next_pos, next_vel))
        pos, vel, t = next_pos, next_vel, next_t

    in_bounds = False
    crossed_opponent = False
    if landing_pos is not None and not hit_net:
        in_bounds = court.is_in_singles_bounds(landing_pos[0], landing_pos[1])
        end_side = court.court_side(landing_pos[1])
        crossed_opponent = (
            (start_side == "near" and end_side == "far")
            or (start_side == "far" and end_side == "near")
        )

    return TrajectoryResult(
        points=points,
        landing_pos=landing_pos,
        landing_time=landing_time,
        net_crossing=net_crossing,
        apex_pos=apex_pos,
        apex_time=apex_time,
        hit_net=hit_net,
        in_singles_bounds=in_bounds,
        crossed_to_opponent_court=crossed_opponent,
        termination_reason=termination_reason,
    )


# ---------------------------------------------------------------------------
# Inverse Solvers (Shooting Method)
# ---------------------------------------------------------------------------

def _solve_3x3(a: List[List[float]], b: List[float]) -> Optional[Vec3]:
    """Solve a 3x3 linear system A x = b via Gaussian elimination with partial pivoting."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
        piv_val = m[col][col]
        for r in range(col + 1, 3):
            factor = m[r][col] / piv_val
            for c in range(col, 4):
                m[r][c] -= factor * m[col][c]

    x = [0.0, 0.0, 0.0]
    for r in range(2, -1, -1):
        s = m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / m[r][r]
    return (x[0], x[1], x[2])


def _velocity_angles(vel0: Vec3) -> Tuple[float, float, float]:
    """Return (speed, elevation_deg, azimuth_deg) for a 3D velocity vector."""
    speed = vec_norm(vel0)
    horiz = math.hypot(vel0[0], vel0[1])
    elevation_deg = math.degrees(math.atan2(vel0[2], horiz))
    azimuth_deg = math.degrees(math.atan2(vel0[1], vel0[0]))
    return speed, elevation_deg, azimuth_deg


def solve_initial_velocity_for_flight_time(
    pos0: Vec3,
    target_pos: Vec3,
    flight_time: float,
    params: ShuttlePhysicsParams = ShuttlePhysicsParams(),
    court: BWFSinglesCourt = BWFSinglesCourt(),
    dt: float = 0.004,
    tol: float = 1e-4,
    max_iter: int = 30,
) -> InverseSolveResult:
    """Estimate initial velocity v0 so shuttle reaches target_pos at t = flight_time.

    Uses a damped 3D Newton-Raphson shooting method with finite-difference Jacobian
    and backtracking line search.
    """
    if flight_time <= 0.0:
        raise ValueError("flight_time must be positive.")

    # Analytical initial guess compensating for quadratic drag decay length L = v_T^2 / g
    dp = vec_sub(target_pos, pos0)
    horiz_dist = math.hypot(dp[0], dp[1])
    L = params.characteristic_length
    exp_arg = min(horiz_dist / max(L, 1e-3), 3.5)
    v_horiz_guess = (L * (math.exp(exp_arg) - 1.0)) / flight_time if horiz_dist > 1e-6 else 0.0
    if horiz_dist > 1e-6:
        vx0 = v_horiz_guess * (dp[0] / horiz_dist)
        vy0 = v_horiz_guess * (dp[1] / horiz_dist)
    else:
        vx0, vy0 = 0.0, 0.0
    vz0 = (dp[2] + 0.5 * params.gravity * flight_time * flight_time) / flight_time
    vel = (vx0, vy0, vz0)

    eps = 1e-3
    converged = False
    err = float("inf")
    it = 0

    for it in range(1, max_iter + 1):
        p_end, _ = integrate_to_time(pos0, vel, flight_time, params=params, dt=dt)
        res = vec_sub(p_end, target_pos)
        err = vec_norm(res)
        if err <= tol:
            converged = True
            break

        # Finite-difference 3x3 Jacobian J_ij = d(p_end_i) / d(v0_j)
        jac = [[0.0, 0.0, 0.0] for _ in range(3)]
        for j in range(3):
            dv = [0.0, 0.0, 0.0]
            dv[j] = eps
            v_pert = (vel[0] + dv[0], vel[1] + dv[1], vel[2] + dv[2])
            p_pert, _ = integrate_to_time(pos0, v_pert, flight_time, params=params, dt=dt)
            for i in range(3):
                jac[i][j] = (p_pert[i] - p_end[i]) / eps

        step = _solve_3x3(jac, [-res[0], -res[1], -res[2]])
        if step is None:
            break

        step_norm = vec_norm(step)
        if step_norm > 40.0:
            step = vec_scale(step, 40.0 / step_norm)

        # Backtracking line search
        alpha = 1.0
        improved = False
        while alpha >= 1e-3:
            cand_vel = vec_add(vel, vec_scale(step, alpha))
            cand_p, _ = integrate_to_time(pos0, cand_vel, flight_time, params=params, dt=dt)
            cand_err = vec_norm(vec_sub(cand_p, target_pos))
            if cand_err < err:
                vel = cand_vel
                err = cand_err
                improved = True
                break
            alpha *= 0.5

        if not improved:
            break
        if err <= tol:
            converged = True
            break

    traj = simulate_trajectory(
        pos0,
        vel,
        params=params,
        court=court,
        dt=min(dt, 0.002),
        max_time=max(flight_time * 1.5, 4.0),
        stop_on_net=False,
        stop_on_ground=(target_pos[2] <= 1e-3),
    )
    speed, elev_deg, azim_deg = _velocity_angles(vel)
    return InverseSolveResult(
        initial_velocity=vel,
        speed=speed,
        elevation_deg=elev_deg,
        azimuth_deg=azim_deg,
        flight_time=flight_time,
        position_error=err,
        converged=converged,
        iterations=it,
        trajectory=traj,
    )


def solve_initial_velocity_for_angle(
    pos0: Vec3,
    landing_pos: Vec3,
    elevation_deg: float,
    params: ShuttlePhysicsParams = ShuttlePhysicsParams(),
    court: BWFSinglesCourt = BWFSinglesCourt(),
    dt: float = 0.002,
    speed_bounds: Tuple[float, float] = (1.0, 140.0),
    tol: float = 1e-3,
    max_iter: int = 50,
) -> InverseSolveResult:
    """Estimate initial speed v0 along a fixed launch elevation angle to land at landing_pos.

    Assumes landing_pos[2] == 0.0 (ground landing) and negligible crosswind.
    Uses monotonic bisection on launch speed, followed by 3D Newton refinement
    when wind is non-zero.
    """
    dx = landing_pos[0] - pos0[0]
    dy = landing_pos[1] - pos0[1]
    target_range = math.hypot(dx, dy)
    if target_range < 1e-6:
        raise ValueError("Horizontal distance between pos0 and landing_pos must be > 0.")

    ux = dx / target_range
    uy = dy / target_range
    elev_rad = math.radians(elevation_deg)
    cos_e = math.cos(elev_rad)
    sin_e = math.sin(elev_rad)

    def _range_for_speed(speed: float) -> Tuple[float, TrajectoryResult]:
        v0 = (speed * cos_e * ux, speed * cos_e * uy, speed * sin_e)
        traj = simulate_trajectory(
            pos0,
            v0,
            params=params,
            court=court,
            dt=dt,
            max_time=5.0,
            stop_on_net=False,
            stop_on_ground=True,
        )
        if traj.landing_pos is None:
            return 0.0, traj
        r = math.hypot(traj.landing_pos[0] - pos0[0], traj.landing_pos[1] - pos0[1])
        return r, traj

    lo, hi = speed_bounds
    r_lo, traj_lo = _range_for_speed(lo)
    r_hi, traj_hi = _range_for_speed(hi)

    best_speed = lo
    best_traj = traj_lo
    best_err = abs(r_lo - target_range)
    converged = False
    it = 0

    if r_lo <= target_range <= r_hi:
        for it in range(1, max_iter + 1):
            mid = 0.5 * (lo + hi)
            r_mid, traj_mid = _range_for_speed(mid)
            err = abs(r_mid - target_range)
            if err < best_err:
                best_err = err
                best_speed = mid
                best_traj = traj_mid
            if err <= tol:
                converged = True
                break
            if r_mid < target_range:
                lo = mid
            else:
                hi = mid
    else:
        if abs(r_hi - target_range) < best_err:
            best_err = abs(r_hi - target_range)
            best_speed = hi
            best_traj = traj_hi

    vel0 = (best_speed * cos_e * ux, best_speed * cos_e * uy, best_speed * sin_e)
    flight_t = best_traj.landing_time if best_traj.landing_time is not None else 0.0

    if converged and vec_norm(params.wind) > 1e-6 and flight_t > 0.0:
        return solve_initial_velocity_for_flight_time(
            pos0,
            (landing_pos[0], landing_pos[1], 0.0),
            flight_t,
            params=params,
            court=court,
            dt=dt,
            tol=tol,
        )

    speed, elev_out, azim_out = _velocity_angles(vel0)
    pos_err = (
        vec_dist(best_traj.landing_pos, (landing_pos[0], landing_pos[1], 0.0))
        if best_traj.landing_pos is not None
        else float("inf")
    )
    return InverseSolveResult(
        initial_velocity=vel0,
        speed=speed,
        elevation_deg=elev_out,
        azimuth_deg=azim_out,
        flight_time=flight_t,
        position_error=pos_err,
        converged=converged and pos_err <= max(tol * 2.0, 5e-3),
        iterations=it,
        trajectory=best_traj,
    )


def estimate_initial_velocity(
    pos0: Vec3,
    landing_pos: Vec3,
    flight_time: Optional[float] = None,
    elevation_deg: Optional[float] = None,
    min_net_clearance: float = 0.05,
    params: ShuttlePhysicsParams = ShuttlePhysicsParams(),
    court: BWFSinglesCourt = BWFSinglesCourt(),
) -> InverseSolveResult:
    """High-level inverse solver to estimate initial velocity from hit & landing coords.

    - If `flight_time` is provided: solves the exact 3D boundary-value problem.
    - Else if `elevation_deg` is provided: solves for launch speed at that angle.
    - Else: searches candidate launch angles [-12 deg .. +55 deg] and selects the
      minimum-speed feasible trajectory that clears the net by `min_net_clearance`.
    """
    if flight_time is not None:
        return solve_initial_velocity_for_flight_time(
            pos0, landing_pos, flight_time, params=params, court=court
        )
    if elevation_deg is not None:
        return solve_initial_velocity_for_angle(
            pos0, landing_pos, elevation_deg, params=params, court=court
        )

    best_result: Optional[InverseSolveResult] = None
    for angle in range(-12, 56, 3):
        cand = solve_initial_velocity_for_angle(
            pos0, landing_pos, float(angle), params=params, court=court
        )
        if not cand.converged:
            continue
        nc = cand.trajectory.net_crossing
        clears_net = (nc is None) or (nc.clearance >= min_net_clearance)
        if clears_net:
            if best_result is None or cand.speed < best_result.speed:
                best_result = cand

    if best_result is not None:
        return best_result

    return solve_initial_velocity_for_angle(
        pos0, landing_pos, 35.0, params=params, court=court
    )


# ---------------------------------------------------------------------------
# Self-tests & verification
# ---------------------------------------------------------------------------

def _run_self_tests() -> None:
    params = ShuttlePhysicsParams(terminal_velocity=6.8)
    court = BWFSinglesCourt()

    # 1. Analytical vertical drop verification:
    #    z(t) = z0 - (v_T^2 / g) * ln(cosh(g * t / v_T))
    #    vz(t) = -v_T * tanh(g * t / v_T)
    z0 = 50.0
    t_test = 2.0
    pos_num, vel_num = integrate_to_time((0.0, 0.0, z0), (0.0, 0.0, 0.0), t_test, params=params, dt=0.002)
    z_exact = z0 - (params.terminal_velocity ** 2 / params.gravity) * math.log(
        math.cosh(params.gravity * t_test / params.terminal_velocity)
    )
    vz_exact = -params.terminal_velocity * math.tanh(
        params.gravity * t_test / params.terminal_velocity
    )
    assert abs(pos_num[2] - z_exact) < 1e-6, f"z error: {abs(pos_num[2] - z_exact)}"
    assert abs(vel_num[2] - vz_exact) < 1e-6, f"vz error: {abs(vel_num[2] - vz_exact)}"

    # 2. BWF court & net height checks
    assert math.isclose(court.net_height_at(0.0), 1.524, rel_tol=1e-9)
    assert math.isclose(court.net_height_at(3.05), 1.550, rel_tol=1e-9)
    assert math.isclose(court.net_height_at(-3.05), 1.550, rel_tol=1e-9)
    assert court.is_in_singles_bounds(2.58, 6.69)
    assert not court.is_in_singles_bounds(2.60, 0.0)
    assert not court.is_in_singles_bounds(0.0, 6.75)

    # 3. Forward shot simulations: smash, clear, and net fault
    smash = simulate_trajectory(
        pos0=(0.2, -3.5, 2.85),
        vel0=(0.5, 65.0, -14.0),
        params=params,
        court=court,
    )
    assert not smash.hit_net and smash.in_singles_bounds and smash.crossed_to_opponent_court

    clear = simulate_trajectory(
        pos0=(-1.2, -5.5, 2.60),
        vel0=(3.5, 42.0, 32.0),
        params=params,
        court=court,
    )
    assert not clear.hit_net and clear.crossed_to_opponent_court and clear.apex_pos[2] > 6.0

    net_fault = simulate_trajectory(
        pos0=(0.0, -3.0, 1.40),
        vel0=(0.0, 25.0, -2.0),
        params=params,
        court=court,
    )
    assert net_fault.hit_net and net_fault.termination_reason == "net_collision"

    # 4. Inverse solver round-trip (known flight time)
    hit = (-1.5, -5.0, 2.65)
    target = (1.8, 5.2, 0.0)
    inv_t = solve_initial_velocity_for_flight_time(hit, target, flight_time=1.35, params=params, court=court)
    assert inv_t.converged, f"Flight-time inverse solver failed: err={inv_t.position_error}"
    assert inv_t.position_error < 1e-3, f"Position error too large: {inv_t.position_error}"

    # 5. Inverse solver round-trip (fixed elevation angle)
    inv_a = solve_initial_velocity_for_angle(hit, target, elevation_deg=32.0, params=params, court=court)
    assert inv_a.converged, f"Angle inverse solver failed: err={inv_a.position_error}"
    assert inv_a.position_error < 5e-3, f"Angle solver landing error: {inv_a.position_error}"

    # 6. High-level auto-angle inverse solver (clears net)
    inv_auto = estimate_initial_velocity(hit, (1.2, 2.5, 0.0), params=params, court=court)
    assert inv_auto.converged
    assert inv_auto.trajectory.net_crossing is not None
    assert inv_auto.trajectory.net_crossing.clearance >= 0.05

    print("All shuttle_aerodynamics self-tests passed!")
    print(
        f"  Smash:   t={smash.landing_time:.3f}s, land={tuple(round(c, 2) for c in smash.landing_pos)}, "
        f"net_clear={smash.net_crossing.clearance:.2f}m"
    )
    print(
        f"  Clear:   t={clear.landing_time:.3f}s, apex_z={clear.apex_pos[2]:.2f}m, "
        f"land={tuple(round(c, 2) for c in clear.landing_pos)}"
    )
    print(
        f"  Inv(T):  v0={inv_t.speed:.2f}m/s ({inv_t.elevation_deg:.1f} deg), "
        f"err={inv_t.position_error:.2e}m, iters={inv_t.iterations}"
    )
    print(
        f"  Inv(ang):v0={inv_a.speed:.2f}m/s ({inv_a.elevation_deg:.1f} deg), "
        f"t={inv_a.flight_time:.3f}s, err={inv_a.position_error:.2e}m"
    )
    print(
        f"  Inv(auto):v0={inv_auto.speed:.2f}m/s ({inv_auto.elevation_deg:.1f} deg), "
        f"net_clear={inv_auto.trajectory.net_crossing.clearance:.2f}m"
    )


if __name__ == "__main__":
    _run_self_tests()
