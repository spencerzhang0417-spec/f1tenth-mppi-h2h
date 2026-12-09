#!/usr/bin/env python3
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
import sys
import types
try:
    import numba  # noqa: F401
except Exception:  # car: numba missing / broken -> run utils' @njit functions as plain Python
    def _njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f
    sys.modules['numba'] = types.SimpleNamespace(njit=_njit)
from utils import calc_interpolated_ref_trajectory
import h2h as h2h_lib  # added: head-to-head (opponent tracking, follow, pass)
import lines as lines_lib  # added: alternative racing lines as offsets from the raceline

# TODO CHECK: include needed ROS msg type headers and libraries
import dataclasses
import gc
import os
import time
import re
from collections import deque
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA, Float64
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs.msg import Joy, LaserScan
from scipy.ndimage import distance_transform_edt

# added: keep compiled programs on disk, so a restart with the same config loads the warm-up
# compiles instead of compiling again (a config change still compiles once, then is cached too)
jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/mppi_jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)


@dataclass(frozen=True)
class MPPIConfig:
    # frozen so jax.jit can take it as a static argument: use tuples, not arrays
    NX: int = 4  # length of state vector: x = [p_x, p_y, yaw, v]
    NU: int = 2  # length of input vector: u = [a, delta]
    T: int = 1024  # number of sampled control sequences
    H: int = 20  # horizon length
    DT: float = 0.05  # time step [s]
    INTEGRATOR: str = "euler"  # "euler" or "rk4" (bonus)

    # ---------------------------------------------------
    # TODO: you may need to tune the following parameters
    LAMBDA: float = 0.01  # temperature
    U_STD: tuple = (1.0, 0.1)  # std of the sampled inputs [a, delta]
    Q: tuple = (5.0, 5.0, 1.0, 1.0)  # state error cost [x, y, yaw, v]
    Qf: tuple = (5.0, 5.0, 1.0, 1.0)  # final state error cost [x, y, yaw, v]
    R: tuple = (0.01, 0.01)  # input cost [a, delta]
    Rd: tuple = (0.01, 1.0)  # input difference cost [a, delta]
    # ---------------------------------------------------

    WB: float = 0.33  # Wheelbase [m]
    # added: the yaw rate per side, x the bicycle model's v tan(delta) / WB (delta > 0 = left).
    # A car whose steering linkage turns one way further than the other for the same command
    YAW_GAIN_LEFT: float = 1.0
    YAW_GAIN_RIGHT: float = 1.0
    # added: understeer that grows with speed. Yaw rate = gain * v tan(delta) / (WB + UNDERSTEER_K v^2),
    # UNDERSTEER_K in rad per m/s^2 of lateral acceleration. 0 = the model as it was
    UNDERSTEER_K: float = 0.0
    # added: the tyres. The lateral acceleration v * yaw rate of the model above goes into saturation at
    # UNDERSTEER_AY [m/s^2]: a_y = UNDERSTEER_AY tanh(a_y of the line above / UNDERSTEER_AY). 0 = off
    UNDERSTEER_AY: float = 0.0
    MIN_STEER: float = -0.4189  # minimum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MIN_ACCEL: float = -3.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    MIN_SPEED: float = 0.0  # minimum speed [m/s]
    MAX_SPEED: float = 6.0  # maximum speed [m/s]

    # ---------------- added options (not in the skeleton) ----------------
    # extra cost terms (README III.b: constraints enforced as penalties)
    SPEED_PENALTY: float = 50.0     # weight on (v - MAX_SPEED)^2 and (MIN_SPEED - v)^2
    OFFTRACK_DIST: float = 0.6      # [m] allowed lateral distance from the reference path
    OFFTRACK_PENALTY: float = 50.0  # cost per step beyond OFFTRACK_DIST (0 disables)
    # Bonus: proposal distribution. "clip" = Gaussian + clipping (README default),
    #        "truncnorm" = Gaussian truncated to the input bounds
    SAMPLING: str = "clip"
    # Bonus: covariance update (README IV.5). When True the node uses mppi_step_cov()
    ADAPTIVE_COV: bool = False
    COV_ALPHA: float = 0.3            # blend: Sigma <- (1-a) Sigma_prior + a Sigma_weighted
    COV_MIN_STD: tuple = (0.2, 0.02)  # floor on the std so the proposal never collapses
    # MPPI iterations per odom message: N_ITER_COLD right after a (re)start from U = 0,
    # N_ITER afterwards (the warm start already carries the previous solution)
    N_ITER_COLD: int = 10
    N_ITER: int = 1
    # adaptive temperature: > 0 picks lambda at every step so the effective sample size
    # ESS = 1 / sum(w^2) is about ESS_TARGET * T. The [0, 1] normalization makes a fixed
    # LAMBDA depend on the worst sample: one collision sample squeezes everything else
    # near 0 (ESS ~T/2, plain average), none spreads them out (ESS ~1, only the best counts).
    # 0 = fixed LAMBDA (the skeleton's behavior)
    ESS_TARGET: float = 0.0
    # obstacle avoidance from /scan (only used when avoid_obstacles is True)
    OBS_RES: float = 0.05      # [m] cell size of the local grid built from the scan
    OBS_CELLS: int = 160       # grid is OBS_CELLS x OBS_CELLS around the car (160 * 0.05 = 8 m)
    # 5 circles of radius 0.17 cover the 0.58 x 0.31 m car (corners are 0.163 m from the end
    # circles) while staying only 1.5 cm wider than the car, so ~0.4 m gaps are still passable
    OBS_CIRCLES: tuple = (-0.24, -0.12, 0.0, 0.12, 0.24)  # [m] circle centers along the car
    OBS_RADIUS: float = 0.17   # [m] circle center closer than this to a scan point = collision
    OBS_MARGIN: float = 0.22   # [m] start the soft penalty at this clearance
    OBS_HARD: float = 100.0    # cost per step in collision
    OBS_SOFT: float = 100.0    # weight on (OBS_MARGIN - d)^2
    # head-to-head: moving cars from the LiDAR tracker (only used when h2h is True)
    OPP_MAX: int = 3                          # cars in the cost (4-car race: 3 opponents)
    OPP_CIRCLES: tuple = (-0.17, 0.0, 0.17)   # [m] circle centers along an opponent, from its center
    OPP_RADIUS: float = 0.38   # [m] ego circle center closer than this to an opponent circle = collision
    OPP_MARGIN: float = 0.65   # [m] start the soft penalty at this distance
    OPP_HARD: float = 200.0    # cost per step in collision
    OPP_SOFT: float = 200.0    # weight on (OPP_MARGIN - d)^2
    EGO_CENTER: float = 0.165  # [m] the ego's body center ahead of its pose point
    # added: a cost on steering beyond the tyres. The model's lateral acceleration saturates at UNDERSTEER_AY: at
    # 5 m/s every steering angle above ~0.12 rad gives the same yaw rate (60 deg/s), so more steering costs the
    # plan nothing. The car does not saturate like that when the steering goes back and forth: bags of
    # 2026-12-05, main straight above 4.5 m/s, yaw rate 140 ms after the command: as the model up to 0.12 rad,
    # then 1.2 x (0.14 rad), 1.4 x (0.18), 1.65 x (0.22), 1.9 x (0.30). The passes that wobbled had the command
    # above 0.12 rad 51-66 % of the time, the calm ones 11-21 %.
    # cost = STEER_SAT_PENALTY * max(|a_lin| - STEER_SAT_AY, 0)^2 per step, a_lin = v x the model's yaw rate
    # WITHOUT the saturation [m/s^2]. 6.5 is where the saturated value is 4.5, the grip measured in steady
    # circles (4.5-4.9). 0 = off (the cost as it was)
    STEER_SAT_PENALTY: float = 0.0
    STEER_SAT_AY: float = 6.5


def yaw_rate(v, delta, cfg, xp=jnp):
    """Added: the yaw rate [rad/s] of the model at speed v with the steering angle delta. The bicycle model
    v tan(delta) / WB x the gain of the side; with UNDERSTEER_K the wheelbase grows with v^2; with
    UNDERSTEER_AY the lateral acceleration saturates. xp: jnp (rollouts) or np (latency prediction, detour)"""
    gain = xp.where(delta > 0.0, cfg.YAW_GAIN_LEFT, cfg.YAW_GAIN_RIGHT)
    w = gain * v * xp.tan(delta) / (cfg.WB + cfg.UNDERSTEER_K * v * v)
    if cfg.UNDERSTEER_AY > 0.0:
        x = v * w / cfg.UNDERSTEER_AY
        small = xp.abs(x) < 1e-3
        w = w * xp.where(small, 1.0, xp.tanh(x) / xp.where(small, 1.0, x))
    return w


def dynamics(x, u, cfg):
    """
    Kinematic bicycle model f(x, u) of a single state (README Section II.a)
    Use jnp instead of np or math so JAX can trace it.
    :param x: state [p_x, p_y, yaw, v], shape (NX,)
    :param u: input [a, delta], shape (NU,)
    :param cfg: MPPIConfig, cfg.WB is the wheelbase
    :return: dx/dt, shape (NX,)
    """
    # TODO: fill in the kinematic model
    yaw, v = x[2], x[3]
    a, delta = u[0], u[1]
    # added: per-side yaw gain, understeer (yaw_rate(); all off = the bicycle model as it was)
    return jnp.stack([
        v * jnp.cos(yaw),
        v * jnp.sin(yaw),
        yaw_rate(v, delta, cfg),
        a,
    ])


def step_euler(x, u, cfg):
    """
    Forward Euler step: x_{k+1} = x_k + f(x_k, u_k) * DT (README Section II.b.i)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the Euler step
    return x + dynamics(x, u, cfg) * cfg.DT


def step_rk4(x, u, cfg):
    """
    Bonus: Runge-Kutta 4 step (README Section II.b.ii)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the RK4 step
    dt = cfg.DT
    k1 = dynamics(x, u, cfg)
    k2 = dynamics(x + 0.5 * dt * k1, u, cfg)
    k3 = dynamics(x + 0.5 * dt * k2, u, cfg)
    k4 = dynamics(x + dt * k3, u, cfg)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def step(x, u, cfg):
    """
    Discretized dynamics F(x, u): the state after DT, holding u constant
    """
    if cfg.INTEGRATOR == "rk4":
        return step_rk4(x, u, cfg)
    return step_euler(x, u, cfg)


def simulate(x0, U, cfg):
    """
    Simulate one control sequence from x0
    :param x0: initial state, shape (NX,)
    :param U: control sequence u_0 ... u_{H-1}, shape (H, NU)
    :return: states x_0 ... x_H, shape (H+1, NX), starting with x0
    """
    # TODO: apply step() H times. A for loop works, but jax.lax.scan compiles
    #       much faster: jax.lax.scan(f, x0, U) calls carry, out = f(carry, u)
    #       for each row u of U and returns the last carry and the stacked outs
    x0 = jnp.asarray(x0, dtype=jnp.float32)

    def f(x, u):
        x_next = step(x, u, cfg)
        return x_next, x_next

    _, xs = jax.lax.scan(f, x0, U)
    return jnp.concatenate([x0[None, :], xs], axis=0)


def rollout(x0, U, cfg):
    """
    Simulate all T sampled control sequences from x0, in parallel
    :param x0: initial state, shape (NX,)
    :param U: sampled control sequences, shape (T, H, NU)
    :return: states, shape (T, H+1, NX)
    """
    # TODO: vectorize simulate() over the first axis of U with jax.vmap
    #       (its in_axes say which axis of each argument to map over, None for none)
    # cfg is a static Python object, so it is closed over instead of passed to vmap
    return jax.vmap(lambda Uk: simulate(x0, Uk, cfg), in_axes=0)(U)


def cost(X, U, ref, cfg):
    """
    Cost of each step of one trajectory (README Section III.a): c[t] is the cost
    of applying u_t and reaching x_{t+1}
        c[t] = (x_{t+1} - ref_{t+1})^T Q (x_{t+1} - ref_{t+1})   (Qf for the last step)
             + u_t^T R u_t
             + (u_t - u_{t-1})^T Rd (u_t - u_{t-1})              (from t = 1)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param U: inputs u_0 ... u_{H-1}, shape (H, NU)
    :param ref: reference states, shape (H+1, NX)
    :return: c, shape (H,)
    """
    # TODO: Q, Qf, R and Rd are diagonal: e^T Q e = sum(jnp.array(cfg.Q) * e**2)
    # TODO: wrap the heading error to [-pi, pi]
    # TODO: add your own penalties if you want, e.g. for going over cfg.MAX_SPEED
    H = U.shape[0]
    Q = jnp.array(cfg.Q)
    Qf = jnp.array(cfg.Qf)
    R = jnp.array(cfg.R)
    Rd = jnp.array(cfg.Rd)

    # state error of x_1 ... x_H, heading error wrapped to [-pi, pi]
    e = X[1:] - ref[1:]
    e = e.at[:, 2].set(jnp.arctan2(jnp.sin(e[:, 2]), jnp.cos(e[:, 2])))
    W = jnp.tile(Q, (H, 1)).at[H - 1].set(Qf)  # Q for t < H-1, Qf for the last step
    c = jnp.sum(W * e ** 2, axis=1)

    # input cost
    c = c + jnp.sum(R * U ** 2, axis=1)

    # input difference cost, from t = 1
    dU = U[1:] - U[:-1]
    c = c.at[1:].add(jnp.sum(Rd * dU ** 2, axis=1))

    # added (STEER_SAT_PENALTY): steering the model's tyres cannot turn into yaw rate
    if cfg.STEER_SAT_PENALTY > 0.0:
        v_u, d_u = X[:-1, 3], U[:, 1]
        gain = jnp.where(d_u > 0.0, cfg.YAW_GAIN_LEFT, cfg.YAW_GAIN_RIGHT)
        a_lin = gain * v_u * v_u * jnp.tan(d_u) / (cfg.WB + cfg.UNDERSTEER_K * v_u * v_u)
        c = c + cfg.STEER_SAT_PENALTY * jnp.maximum(jnp.abs(a_lin) - cfg.STEER_SAT_AY, 0.0) ** 2

    # extra penalty: speed outside [MIN_SPEED, MAX_SPEED]
    v = X[1:, 3]
    c = c + cfg.SPEED_PENALTY * (jnp.maximum(v - cfg.MAX_SPEED, 0.0) ** 2
                                 + jnp.maximum(cfg.MIN_SPEED - v, 0.0) ** 2)

    # extra penalty: leaving the corridor around the reference path (keeps the car off the walls).
    # distance from each predicted position to the closest reference point
    d = jnp.min(jnp.linalg.norm(X[1:, None, :2] - ref[None, :, :2], axis=-1), axis=1)
    c = c + cfg.OFFTRACK_PENALTY * (d > cfg.OFFTRACK_DIST)
    return c


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step(key, U, x0, ref, cfg):
    """
    One MPPI update (README Section IV)
    :param key: JAX random key, a new one at every call
    :param U: mean control sequence, already warm started, shape (H, NU)
    :param x0: current state, shape (NX,)
    :param ref: reference states, shape (H+1, NX)
    :param cfg: MPPIConfig
    :return: the new mean control sequence, shape (H, NU),
             the sampled trajectories (for visualization), shape (T, H+1, NX),
             and the weights of the samples at each step, shape (T, H)
    For the covariance update (bonus), you may change the inputs and outputs.
    """
    # --------------------------------------------------------
    # TODO 1. Sample: T control sequences around U with noise of std cfg.U_STD
    #         (jax.random.normal(key, shape)), clipped to the input bounds.
    #         Bonus: sample from a truncated distribution instead of clipping

    # TODO 2. Simulate: roll out all T sequences from x0

    # TODO 3. Score: the cost of each step of each sample, c of shape (T, H)
    #         (vectorize cost() with jax.vmap), then the cost-to-go
    #         S[k, t] = c[k, t] + ... + c[k, H-1] (cumsum of the reversed steps)

    # TODO 4. Weight: for each step t, normalize S[:, t] to [0, 1] over the
    #         samples, (S - min) / (max - min + 1e-6), then take its softmax
    #         over the samples, w[:, t] = softmax(-S[:, t] / cfg.LAMBDA)

    # TODO 5. Update: U_new[t] = sum over the samples k of w[k, t] * u_k[t]
    #         Bonus: also update the covariance
    # --------------------------------------------------------
    # Steps 1-5 live in _mppi_update() so the covariance bonus (mppi_step_cov)
    # can reuse them; mppi_step keeps the skeleton's inputs and outputs.
    U_new, X, w, _ = _mppi_update(key, U, x0, ref, _prior_sigma(cfg), cfg)
    return U_new, X, w


# ---------------------------------------------------------------------------
# Added helpers for mppi_step (sampling, update, covariance bonus)
# ---------------------------------------------------------------------------
def _bounds(cfg):
    lo = jnp.array([cfg.MIN_ACCEL, cfg.MIN_STEER])
    hi = jnp.array([cfg.MAX_ACCEL, cfg.MAX_STEER])
    return lo, hi


def _prior_sigma(cfg):
    """Fixed covariance diag(U_STD^2) for every step, shape (H, NU, NU)"""
    return jnp.tile(jnp.diag(jnp.array(cfg.U_STD) ** 2)[None], (cfg.H, 1, 1))


def _sample(key, U, Sigma, cfg):
    """Step 1: T control sequences around U, shape (T, H, NU), inside the input bounds"""
    lo, hi = _bounds(cfg)
    U = jnp.clip(U, lo, hi)
    shape = (cfg.T, cfg.H, cfg.NU)
    if cfg.SAMPLING == "truncnorm":
        # Bonus: Gaussian truncated to [lo, hi] (per-channel std = sqrt(diag Sigma))
        std = jnp.maximum(jnp.sqrt(jnp.diagonal(Sigma, axis1=1, axis2=2)), 1e-6)  # (H, NU)
        z = jax.random.truncated_normal(key, (lo - U) / std, (hi - U) / std, shape)
        u = U + std * z
    else:
        # Gaussian N(U, Sigma_t) (Sigma_t may be full with the covariance bonus), then clip
        L = jnp.linalg.cholesky(Sigma + 1e-9 * jnp.eye(cfg.NU))  # (H, NU, NU)
        z = jax.random.normal(key, shape)
        u = U + jnp.einsum('hij,thj->thi', L, z)
    return jnp.clip(u, lo, hi)  # also guards against round-off for truncnorm


def obstacle_cost(X, obs, cfg):
    """
    Added: per-step obstacle cost of one trajectory, shape (H,)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param obs: (dist, ox, oy) local grid from the scan: dist[r, c] = clearance [m] of the cell
                whose lower-left corner is (ox + c*res, oy + r*res)
    """
    dist, ox, oy = obs
    n = dist.shape[0]
    # car footprint = a few circles along the heading (one point would miss the corners)
    off = jnp.array(cfg.OBS_CIRCLES)                                   # (K,)
    px = X[1:, 0:1] + jnp.cos(X[1:, 2:3]) * off                        # (H, K)
    py = X[1:, 1:2] + jnp.sin(X[1:, 2:3]) * off
    c = jnp.floor((px - ox) / cfg.OBS_RES).astype(jnp.int32)
    r = jnp.floor((py - oy) / cfg.OBS_RES).astype(jnp.int32)
    inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    clr = dist[jnp.clip(r, 0, n - 1), jnp.clip(c, 0, n - 1)]
    clr = jnp.where(inside, clr, cfg.OBS_MARGIN)  # outside the grid: nothing seen, no cost
    clr = jnp.min(clr, axis=1)                    # the closest circle counts
    return cfg.OBS_HARD * (clr < cfg.OBS_RADIUS) \
        + cfg.OBS_SOFT * jnp.maximum(cfg.OBS_MARGIN - clr, 0.0) ** 2


def opponent_cost(X, opp, cfg):
    """
    Added (head-to-head): per-step cost of one trajectory against moving cars, shape (H,)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param opp: predicted opponent poses [x, y, yaw, soft margin] at the same H+1 times, shape (OPP_MAX, H+1, 4);
                unused rows are far away. Unlike the scan grid this is time-indexed: where the
                other car WILL be when the ego gets there, not where it is now
    """
    off_e = jnp.array(cfg.OBS_CIRCLES) + cfg.EGO_CENTER                # (Ke,)
    ex = X[1:, 0:1] + jnp.cos(X[1:, 2:3]) * off_e                      # (H, Ke)
    ey = X[1:, 1:2] + jnp.sin(X[1:, 2:3]) * off_e
    off_o = jnp.array(cfg.OPP_CIRCLES)                                 # (Ko,)
    ox = opp[:, 1:, 0:1] + jnp.cos(opp[:, 1:, 2:3]) * off_o            # (K, H, Ko)
    oy = opp[:, 1:, 1:2] + jnp.sin(opp[:, 1:, 2:3]) * off_o
    d = jnp.sqrt((ex[None, :, :, None] - ox[:, :, None, :]) ** 2
                 + (ey[None, :, :, None] - oy[:, :, None, :]) ** 2 + 1e-9)  # (K, H, Ke, Ko)
    d = jnp.min(d, axis=(2, 3))                                        # (K, H) closest pair per car and step
    # The soft margin comes with each car (opp[..., 3]), not from cfg: next to the car it is
    # passing the ego has to be closer than it should come to any other car. With 0.65 m for
    # all, MPPI held back diagonally behind a car it was 0.6 m beside instead of driving past
    # (the soft cost there is as large as the cost of being 0.5 m/s too slow).
    return cfg.OPP_HARD * jnp.any(d < cfg.OPP_RADIUS, axis=0) \
        + cfg.OPP_SOFT * jnp.max(jnp.maximum(opp[:, 1:, 3] - d, 0.0) ** 2, axis=0)


def _lambda_for_ess(S_n, target, n_iter=16):
    """
    Added: per-step temperature lambda (1, H) with ESS(softmax(-S_n / lambda)) ~= target,
    by bisection on log10(lambda) in [-4, 1] (ESS grows with lambda; with S_n in [0, 1],
    1e-4 keeps only the best sample and 10 weighs all of them about equally)
    """
    def ess(log_lam):
        w = jax.nn.softmax(-S_n / 10.0 ** log_lam, axis=0)
        return 1.0 / jnp.sum(w ** 2, axis=0, keepdims=True)

    def body(_, lo_hi):
        lo, hi = lo_hi
        mid = 0.5 * (lo + hi)
        too_few = ess(mid) < target
        return jnp.where(too_few, mid, lo), jnp.where(too_few, hi, mid)

    shape = (1, S_n.shape[1])
    lo, hi = jax.lax.fori_loop(0, n_iter, body, (jnp.full(shape, -4.0), jnp.full(shape, 1.0)))
    return 10.0 ** (0.5 * (lo + hi))


def _mppi_update(key, U, x0, ref, Sigma, cfg, obs=None, opp=None):
    x0 = jnp.asarray(x0, dtype=jnp.float32)
    ref = jnp.asarray(ref, dtype=jnp.float32)

    # 1. Sample
    u = _sample(key, U, Sigma, cfg)                                   # (T, H, NU)
    # 2. Simulate
    X = rollout(x0, u, cfg)                                           # (T, H+1, NX)
    # 3. Score: per-step cost, then cost-to-go
    c = jax.vmap(lambda Xk, uk: cost(Xk, uk, ref, cfg))(X, u)         # (T, H)
    if obs is not None:  # added: obstacles seen by the scan
        c = c + jax.vmap(lambda Xk: obstacle_cost(Xk, obs, cfg))(X)
    if opp is not None:  # added: moving cars from the tracker
        c = c + jax.vmap(lambda Xk: opponent_cost(Xk, opp, cfg))(X)
    S =jnp.flip(jnp.cumsum(jnp.flip(c, axis=1), axis=1), axis=1)     # S[k,t] = sum_{t'>=t} c[k,t']
    # 4. Weight: normalize each step to [0, 1] over the samples, softmax over the samples
    S_min = jnp.min(S, axis=0, keepdims=True)
    S_max = jnp.max(S, axis=0, keepdims=True)
    S_n = (S - S_min) / (S_max - S_min + 1e-6)
    lam = _lambda_for_ess(S_n, cfg.ESS_TARGET * cfg.T) if cfg.ESS_TARGET > 0.0 else cfg.LAMBDA
    w = jax.nn.softmax(-S_n / lam, axis=0)                            # (T, H), sums to 1 over T
    # 5. Update: weighted average of the samples (stays inside the bounds by construction)
    U_new = jnp.einsum('th,thu->hu', w, u)                            # (H, NU)
    # Bonus: weighted covariance  Sigma_t = sum_k w_t^k (u_t^k - U_t)(u_t^k - U_t)^T
    du = u - U_new[None]
    Sigma_w = jnp.einsum('th,thi,thj->hij', w, du, du)                # (H, NU, NU)
    return U_new, X, w, Sigma_w


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_cov(key, U, Sigma, x0, ref, cfg):
    """
    Bonus: MPPI update that also adapts the proposal covariance (README IV.5).
    :param Sigma: proposal covariance per step, shape (H, NU, NU), already warm started
    :return: U_new, X, w (as mppi_step) and the new covariance, shape (H, NU, NU)
    """
    U_new, X, w, Sigma_w = _mppi_update(key, U, x0, ref, Sigma, cfg)
    # blend with the prior and keep a minimum std so exploration never dies out
    Sigma_new = (1.0 - cfg.COV_ALPHA) * _prior_sigma(cfg) + cfg.COV_ALPHA * Sigma_w
    Sigma_new = Sigma_new + jnp.diag(jnp.array(cfg.COV_MIN_STD) ** 2)[None]
    return U_new, X, w, Sigma_new


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_obs(key, U, x0, ref, obs, cfg):
    """Added: mppi_step plus the obstacle cost of the local scan grid obs = (dist, ox, oy)"""
    U_new, X, w, _ = _mppi_update(key, U, x0, ref, _prior_sigma(cfg), cfg, obs)
    return U_new, X, w


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_cov_obs(key, U, Sigma, x0, ref, obs, cfg):
    """Added: mppi_step_cov plus the obstacle cost"""
    U_new, X, w, Sigma_w = _mppi_update(key, U, x0, ref, Sigma, cfg, obs)
    Sigma_new = (1.0 - cfg.COV_ALPHA) * _prior_sigma(cfg) + cfg.COV_ALPHA * Sigma_w
    Sigma_new = Sigma_new + jnp.diag(jnp.array(cfg.COV_MIN_STD) ** 2)[None]
    return U_new, X, w, Sigma_new


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_h2h(key, U, x0, ref, obs, opp, cfg):
    """Added: mppi_step_obs plus the moving-car cost (opp: see opponent_cost)"""
    U_new, X, w, _ = _mppi_update(key, U, x0, ref, _prior_sigma(cfg), cfg, obs, opp)
    return U_new, X, w


@partial(jax.jit, static_argnames=("cfg",))
def shift_warm_start(U, Sigma, n, cfg):
    """Added: shift U and Sigma n steps forward (repeat the last input, refill Sigma with
    the prior). n is traced, not a slice size, so the shapes never change and a new n
    does not recompile while driving."""
    idx = jnp.arange(cfg.H) + n
    keep = jnp.minimum(idx, cfg.H - 1)
    U_new = U[keep]
    Sigma_new = jnp.where((idx < cfg.H)[:, None, None], Sigma[keep], _prior_sigma(cfg))
    return U_new, Sigma_new


def scan_to_grid(ranges, angles, range_min, px, py, yaw, lidar_offset, cfg, blind_radius=0.8,
                 min_valid=0.1, ahead=0.0):
    """
    Added: LaserScan -> local clearance grid around the car, axis-aligned in the map frame.
    Only cells the scan has actually seen as empty (between the laser and each return) count
    as free. Everything else -- the returns, the inside and far side of obstacles, the space
    behind walls -- counts as blocked, so a gap that only looks open because its far side was
    never seen is not used. Everything within blind_radius of the car is free (unless hit).
    Returns shorter than min_valid are dropped: the car's laser reports ~0.002 m returns off its
    own body, which would put an "obstacle" inside the car and make every sample collide.
    :param ahead: [m] centre the grid this far in front of the car (added). Centred on the car the
        8 m grid only reaches 4 m ahead; wobble_1103_2012 saw a corner obstacle 6 m ahead (1.6-1.9 s at
        3.6-3.9 m/s) but neither the detour nor the slowdown knew about it until it was inside 4 m
    :return: (dist (OBS_CELLS, OBS_CELLS) float32, ox, oy), same layout as obstacle_cost expects.
        numpy, not jnp: every jnp.asarray / jnp.float32 here is its own GPU op (~2-5 ms each on
        the car), while the jitted MPPI step copies numpy arguments to the GPU with the call
    """
    n, res = cfg.OBS_CELLS, cfg.OBS_RES
    half = 0.5 * n * res
    ox, oy = px + ahead * np.cos(yaw) - half, py + ahead * np.sin(yaw) - half
    if len(ranges) == 0:  # no scan (e.g. the warm-up compile): everything free
        return (np.full((n, n), 10.0, dtype=np.float32), np.float32(ox), np.float32(oy))
    lx0 = px + lidar_offset * np.cos(yaw)
    ly0 = py + lidar_offset * np.sin(yaw)
    r_max = 1.45 * half + abs(ahead)  # far enough to reach the grid corners
    valid = np.isfinite(ranges) & (ranges > max(range_min, min_valid))
    hit = valid & (ranges < r_max)
    r_free = np.where(hit, ranges, r_max)
    r_free = np.where(valid | ~np.isfinite(ranges), r_free, 0.0)  # dropped returns: nothing known

    # cos / sin once per beam, not once per sample point along it (~800 vs ~90k)
    cos_b = np.cos(yaw + angles)
    sin_b = np.sin(yaw + angles)

    def to_cells(r, b):
        wx = lx0 + r * cos_b[b]
        wy = ly0 + r * sin_b[b]
        col = ((wx - ox) / res).astype(np.int32)
        row = ((wy - oy) / res).astype(np.int32)
        keep = (row >= 0) & (row < n) & (col >= 0) & (col < n)
        return row[keep], col[keep]

    free = np.zeros((n, n), dtype=bool)
    # free space: one point per cell length along each beam, up to the return (the return's
    # own cell is set back to blocked below)
    t = np.arange(0.0, r_max, res, dtype=np.float32)                        # (S,)
    along = t[None, :] < (r_free[:, None] - 0.25 * res)                     # (B, S)
    bi, si = np.nonzero(along)
    rr, cc = to_cells(t[si], bi)
    free[rr, cc] = True
    # around the car itself (the car body behind the laser and the laser's rear blind spot are
    # never scanned, but nothing else can be where the car is): free unless the scan hit it
    k = int(np.ceil(blind_radius / res))
    c0 = int((px - ox) / res)
    r0 = int((py - oy) / res)
    ys, xs = np.mgrid[max(r0 - k, 0):min(r0 + k + 1, n), max(c0 - k, 0):min(c0 + k + 1, n)]
    near = np.hypot((xs + 0.5) * res + ox - px, (ys + 0.5) * res + oy - py) < blind_radius
    free[ys[near], xs[near]] = True
    # the returns themselves are blocked
    rr, cc = to_cells(ranges[hit], hit)
    free[rr, cc] = False
    dist = distance_transform_edt(free) * res  # distance of every cell to the nearest blocked one
    return (dist.astype(np.float32), np.float32(ox), np.float32(oy))


def strip_grid(obs, px, py, yaw, width, cfg):
    """
    Added (experiment, grid_width): the grid as a strip of `width` m along the car's heading. Cells
    further to the side of the car are outside the grid: nothing there is an obstacle, and the
    clearance of the cells inside does not know about it. What a grid that turns with the car and
    is `width` m wide would give, without building one (race3_data/analysis/grid_fit.py).
    """
    dist, ox, oy = obs
    n = dist.shape[0]
    ctr = (np.arange(n) + 0.5) * cfg.OBS_RES
    lat = -(float(ox) + ctr[None, :] - px) * np.sin(yaw) + (float(oy) + ctr[:, None] - py) * np.cos(yaw)
    inside = np.abs(lat) <= 0.5 * width
    blocked = (np.asarray(dist) <= 0.0) & inside
    d = distance_transform_edt(~blocked) * cfg.OBS_RES if blocked.any() else np.full(dist.shape, 10.0)
    d[~inside] = 10.0
    return (d.astype(np.float32), ox, oy)


def obstacle_speed_factor(ranges, angles, range_min, f_min=0.35,
                          front_half_angle=0.3, front_stop=0.3, front_free=3.0,
                          side_stop=0.2, side_free=0.6):
    """
    Added: reference speed factor in [f_min, 1] from the scan, so the car is already slow
    when it reaches a narrow gap (braking from 3 m/s takes ~1.5 m):
      - front: closest return within +-front_half_angle rad, linear from front_stop to front_free
      - side:  closest return within +-90 deg, linear from side_stop to side_free
    The smaller of the two wins.
    """
    ok = np.isfinite(ranges) & (ranges > max(range_min, 0.1))  # drop the car's own ~0 m returns

    def lin(sel, d0, d1):
        if not sel.any():
            return 1.0
        d = float(np.min(ranges[sel]))
        return float(np.clip(f_min + (1.0 - f_min) * (d - d0) / (d1 - d0), f_min, 1.0))

    f_front = lin(ok & (np.abs(angles) < front_half_angle), front_stop, front_free)
    f_side = lin(ok & (np.abs(angles) < 0.5 * np.pi), side_stop, side_free)
    return min(f_front, f_side)


def path_speed_factor(ranges, angles, lx, ly, yaw, path_xy, width, f_min=0.35, d_stop=0.3, d_free=3.0):
    """
    Added (slow_on_path): the front part of obstacle_speed_factor along the planned path instead of in a
    cone ahead of the car. The closest return that lies within `width` m of the path (path_xy: (M, 2),
    the bent path of the last detour plan, from the car on) counts, by its distance along the path from
    the laser (lx, ly): linear from f_min at d_stop to 1 at d_free. Returns beside the path do not slow
    the car: the plan passes them.
    """
    ok = np.isfinite(ranges) & (ranges > 0.1) & (ranges < d_free + 1.0)
    if not ok.any() or len(path_xy) < 2:
        return 1.0
    a = yaw + angles[ok]
    qx, qy = lx + ranges[ok] * np.cos(a), ly + ranges[ok] * np.sin(a)
    # from the laser to the path (the plan starts where the car will be after the delay, up to ~1 m
    # ahead), then along it: points every ~0.1 m
    j0 = int(np.argmin(np.hypot(path_xy[:, 0] - lx, path_xy[:, 1] - ly)))
    n0 = int(np.hypot(path_xy[j0, 0] - lx, path_xy[j0, 1] - ly) / 0.1) + 1
    pts = np.vstack([np.c_[np.linspace(lx, path_xy[j0, 0], n0, endpoint=False),
                           np.linspace(ly, path_xy[j0, 1], n0, endpoint=False)], path_xy[j0:, :2]])
    d = np.hypot(qx[:, None] - pts[None, :, 0], qy[:, None] - pts[None, :, 1])           # (returns, path points)
    j = np.argmin(d, axis=1)
    ahead = np.r_[0.0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))][j]   # along it, from the laser
    hit = (d[np.arange(len(j)), j] < width) & (j > 0)
    if not hit.any():
        return 1.0
    return float(np.clip(f_min + (1.0 - f_min) * (float(np.min(ahead[hit])) - d_stop) / (d_free - d_stop), f_min, 1.0))


def plan_lateral_offsets(path, obs, cfg, need, scan_view=None, start_offset=0.0,
                         max_offset=1.0, step=0.05, w_smooth=2.0, lead=0, hold_blind=False):
    """
    Added: bend the reference around obstacles. For the next few meters of the waypoint path
    (path: (M, 4) [x, y, yaw, v], ~0.1 m apart) pick a sideways offset at every point by dynamic
    programming over a grid of offsets, so that every point keeps >= need clearance in the scan
    grid and the offset changes by at most one grid step (step) per point (a smooth curve the car
    can follow). One offset for the whole horizon cannot pass a slalom; a per-point one can.
      cost = sum |offset| + w_smooth * |change| ; blocked cells cost 1e3 (soft, so DP always ends)
    A shifted point must also be in front of the scan return in its direction (not behind a wall),
    unless no offset at that point is visible at all (e.g. around a corner): then the grid decides.
    Minimizing sum |offset| keeps the path on the waypoints as long as possible, so a detour starts
    at the last moment (~0.6 m before the obstacle at one step per point) -- later than the car can
    react (~0.35 s of pose + compute + steering delay). Added for that:
      lead: a point counts as blocked if its offset is blocked within the next `lead` points, so the
            detour is complete that many points before the obstacle
      hold_blind: points where every offset is blocked (typically the unseen space behind an
            obstacle) cost nothing, so the DP keeps the detour it is on there; without it they all
            cost 1e3 and |offset| pulls the path back to 0, i.e. no detour until the car sees around
    lead=0, hold_blind=False is the original planner.
    :return: offsets (M,)
    """
    offs = np.arange(-max_offset, max_offset + 1e-9, step)                   # (K,)
    node = _offset_costs(path, obs, cfg, need, offs, scan_view, lead, hold_blind)
    M, K = node.shape
    k0 = int(np.argmin(np.abs(offs - start_offset)))
    INF = 1e12
    J = np.full(K, INF); J[k0] = node[0, k0]
    back = np.zeros((M, K), dtype=int)
    # max one step per point: offset k comes from k+1, k or k-1 (rows dk = -1, 0, 1 below).
    # One (3, K) array per point instead of a np.roll per move (np.roll was ~70% of the time)
    k_idx = np.arange(K)
    move = (w_smooth * step * np.array([1.0, 0.0, 1.0]))[:, None]          # (3, 1)
    Jp = np.full(K + 2, INF)                                                 # J padded by INF
    for m in range(1, M):
        Jp[1:-1] = J
        cand = np.stack((Jp[2:], Jp[1:-1], Jp[:-2])) + move                 # (3, K)
        d = np.argmin(cand, axis=0)                                          # first min wins
        J = cand[d, k_idx] + node[m]
        back[m] = k_idx - (d - 1)                                            # k - dk
    k = int(np.argmin(J))
    out = np.empty(M)
    for m in range(M - 1, -1, -1):
        out[m] = offs[k]
        k = back[m, k]
    return out


def _offset_costs(path, obs, cfg, need, offs, scan_view=None, lead=0, hold_blind=False):
    """
    Added: cost of every (path point, sideways offset) for the detour planners, shape (M, K):
    |offset| + 1e3 where the offset is blocked (see plan_lateral_offsets for scan_view / lead / hold_blind)
    """
    dist = np.asarray(obs[0]); ox, oy = float(obs[1]), float(obs[2])
    n = dist.shape[0]
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])                         # left normals
    px = path[:, 0:1] + offs[None, :] * nx[:, None]                          # (M, K)
    py = path[:, 1:2] + offs[None, :] * ny[:, None]
    c = np.floor((px - ox) / cfg.OBS_RES).astype(int)
    r = np.floor((py - oy) / cfg.OBS_RES).astype(int)
    inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    clr = np.full(px.shape, np.inf)
    clr[inside] = dist[r[inside], c[inside]]
    free = clr >= need
    if scan_view is not None:
        ranges, angles, lx, ly, yaw = scan_view
        d = np.hypot(px - lx, py - ly)
        b = np.arctan2(py - ly, px - lx) - yaw
        b = np.arctan2(np.sin(b), np.cos(b))
        in_fov = (b >= angles[0]) & (b <= angles[-1])
        idx = np.clip(np.round((b - angles[0]) / (angles[1] - angles[0])).astype(int), 0, len(angles) - 1)
        rr = ranges[idx]
        seen = ~in_fov | ~np.isfinite(rr) | (d < rr - 0.1)
        any_seen = seen.any(axis=1, keepdims=True)
        free &= seen | ~any_seen
    M, K = free.shape
    blocked = ~free
    blind = blocked.all(axis=1) if hold_blind else np.zeros(M, dtype=bool)  # (M,)
    if lead > 0:
        # spread real obstacles (not the blind points) `lead` points back AND forward: MPPI tracks
        # points up to a horizon ahead, so a path that turns back right after the obstacle gets its
        # corner cut into the obstacle (seen in the closed-loop sim)
        src = blocked & ~blind[:, None]
        spread = src.copy()
        for s in range(1, min(lead, M - 1) + 1):
            spread[:-s] |= src[s:]
            spread[s:] |= src[:-s]
        blocked = blocked | spread
    node = np.abs(offs)[None, :] + np.where(blocked, 1e3, 0.0)               # (M, K)
    node[blind] = 0.0
    return node


def plan_lateral_offsets_curv(path, obs, cfg, need, start_offset=0.0, start_slope=0.0,
                              kmax_left=1.0, kmax_right=1.0, max_offset=1.0, station=0.5, step=0.1,
                              max_slope=0.5, w_smooth=2.0, lead=0, hold_blind=False, prev=None, w_prev=0.0,
                              ay=0.0, v=0.0, info=None, v_gentle=0.0, station_auto=False):
    """
    Added: plan_lateral_offsets with the car's turning limit. bags wobble_1103_1647 (99 s / 163 s): an
    obstacle on the apex of a hairpin the waypoints already drive at ~R 1.07 m (the car's limit ~1.05 m).
    The point-by-point DP picked the inside gap but has no idea of curvature, so the bent path asked for
    a much tighter turn than the car can do, and MPPI hesitated between straight and full left until it
    was too late. Here the offsets are chosen on stations `station` m apart, and every three stations
    in a row form a curve whose curvature must stay within [-kmax_right, kmax_left] (left > 0). The
    first curve starts at the car: its offset (start_offset) and heading (start_slope = tan(yaw - path
    yaw)), so an inside line that should have been started earlier is seen as undrivable.
      cost = sum |offset| + w_smooth * |change| (+ w_prev * |offset - prev|) per path point,
             + 1e3 for every blocked point or too sharp curve (soft, so the DP always ends)
    prev: the last plan on the current path points (nan where none): w_prev > 0 keeps the side chosen
    in the last control steps instead of flipping between two detours from one scan to the next.
    ay, v (added): the tyres' limit. A curve may not be sharper than ay / v^2 either (v = the car's speed
    now): at 6 m/s and 3.7 m/s^2 that is R 9.7 m, where the steering limit alone allows 0.76 m. Without it
    the plan around a car parked on a straight is a swerve the car cannot drive, the plan counts as free
    and nothing brakes (simulator with the car's grip, 5.5-5.8 m/s: rear-end hits in 3 of 4 runs).
    info (added): a dict that gets 'd' [m along the path] and 'v_lim' [m/s] per station: sqrt(ay / the
    plan's curvature there) where the plan is sharper than the waypoints are, inf elsewhere. The speed
    the plan can be driven at; the node brakes for it.
    v_gentle (added, 0 = off): the speed the car should have here (the waypoints'). The limit ay / v^2
    is taken at the speed the car has NOW: the slower the car, the sharper the curves the plan may use,
    it uses them (|offset| is cheapest back on the line at once), and the speed the plan can be driven
    at comes out as the speed the car has: the car that braked for an obstacle stays that slow until
    nothing is on the path any more (bags run_1202_130956 / 131913: the reference at 1.8 m/s for
    0.6-1.5 m after the obstacle; this function alone, car 0.6 m off the line with something else on
    the line 4.5 m ahead: speed 2.5 / 3.0 / 4.0 m/s for a car at 2 / 3 / 4 m/s). With v_gentle a curve
    sharper than ay / v_gentle^2 costs GENTLE_COST (x 1 + the relative excess): used where nothing
    gentler passes, as before, but not to come back onto the line early. Same case: 5 m/s, back on the
    line over 3-4 m instead of 1.5-2 m. A weight on |offset| does not do this: x 0.2 gives the same
    plans, x 0.02 plans that never come back.
    station_auto (added): the rule for the tyres' limit below, for the steering limit as well. The stations
    are spread until the gentlest curve the grid can draw (one offset step over three stations, step /
    station^2 = 0.40 1/m at 0.5 m) is one the limit allows. With the understeer model the limit shrinks with
    speed (0.59 1/m at 3 m/s, 0.34 at 4, 0.22 at 5, 0.15 at 6): above ~3.7 m/s every plan that is not
    straight on the grid broke it, also the one that only brings a car that is 0.15 m off the line and 8 deg
    off its heading back. Replay of bag run_1205_163113 (scripts/replay_bend.py), straight at > 4.5 m/s: 88
    of 185 plans not free, 99 % of them on a curve and 83 % on the curve at the car; with stations 0.85 m
    apart 29, and in the 59 that became free the not-free plan was 0.20 m (median) from the free one 1-5 m
    ahead. Below ~3.7 m/s the stations stay as they are.
    :return: offsets (M,), True if no point is blocked and every curve is drivable
    """
    M = len(path)
    ds = float(np.mean(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))) if M > 1 else 0.1
    fstep = 0.05
    offs_f = np.arange(-max_offset, max_offset + 1e-9, fstep)               # fine grid of the costs
    node = _offset_costs(path, obs, cfg, need, offs_f, None, lead, hold_blind)
    if prev is not None and w_prev > 0.0:
        has = np.isfinite(prev)
        node[has] += w_prev * np.abs(offs_f[None, :] - prev[has, None])
    if ay > 0.0 and not np.any(node[:, int(np.argmin(np.abs(offs_f)))] >= 1e3):
        # Nothing stands on the path itself: no detour, so nothing for the tyres' limit to judge. (Applied
        # to every plan, it could not bring a car that is 0.2 m off the line in an S-bend back onto it
        # "within the limit", planned on outwards instead, and the car followed: up to 0.73 m off the
        # raceline on an empty track, 1 s a lap.)
        ay = 0.0
    if ay > 0.0:
        k_grip = ay / max(v, 1.0) ** 2
        kmax_left, kmax_right = min(kmax_left, k_grip), min(kmax_right, k_grip)
        # one offset step between three stations in a row is a curvature of step / station^2: the
        # stations must be far enough apart for the gentlest curve to be one the limit allows
        station = max(station, float(np.sqrt(step / k_grip)))
    if station_auto:
        # (after the tyres' limit: with it in force the limits are the smaller of the two)
        station = max(station, float(np.sqrt(step / max(min(kmax_left, kmax_right), 1e-3))))
    k_gentle = 0.0
    if ay > 0.0 and v_gentle > max(v, 1.0):
        k_gentle = ay / v_gentle ** 2
        station = max(station, float(np.sqrt(step / k_gentle)))   # the gentle curve must be on the grid too
    L = max(1, int(round(station / ds)))
    sta = np.arange(0, M, L)
    if len(sta) < 3:
        return np.full(M, float(np.clip(start_offset, -max_offset, max_offset))), True
    offs = np.arange(-max_offset, max_offset + 1e-9, step)                   # (K,) station offsets
    K = len(offs)
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])
    SX = path[sta, 0:1] + offs[None, :] * nx[sta, None]                       # (S, K) station points
    SY = path[sta, 1:2] + offs[None, :] * ny[sta, None]
    INF = 1e12

    def edge(j):
        """(K, K) cost of going from offset k at station j to k' at station j+1"""
        m0, m1 = sta[j], sta[j + 1]
        do = offs[None, :] - offs[:, None]
        c = w_smooth * np.abs(do) + np.where(np.abs(do) > max_slope * (m1 - m0) * ds + 1e-9, INF, 0.0)
        for m in range(m0 + 1, m1 + 1):
            o = offs[:, None] + do * (m - m0) / (m1 - m0)
            kf = np.clip(np.round((o + max_offset) / fstep).astype(int), 0, len(offs_f) - 1)
            c = c + node[m, kf]
        return c

    def kappa(ax, ay, bx, by, cx, cy):
        """signed curvature of the circle through a, b, c (left > 0)"""
        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        den = np.hypot(bx - ax, by - ay) * np.hypot(cx - bx, cy - by) * np.hypot(cx - ax, cy - ay) + 1e-9
        return 2.0 * cross / den

    # the waypoints themselves are driven every lap: a station may always be as sharp as the waypoints
    # there (their hairpin is ~R 1.07 m, right at the car's limit, and the 3-point estimate scatters)
    i_mid = int(np.argmin(np.abs(offs)))
    k_base = np.zeros(len(sta))
    k_base[1:-1] = kappa(SX[:-2, i_mid], SY[:-2, i_mid], SX[1:-1, i_mid], SY[1:-1, i_mid], SX[2:, i_mid], SY[2:, i_mid])
    k_base[0] = k_base[1]
    lim_l = np.maximum(kmax_left, 1.05 * k_base)
    lim_r = np.maximum(kmax_right, -1.05 * k_base)
    GENTLE_COST = 20.0    # (v_gentle) per station; |offset| held 0.3 m for 2 m longer costs 6
    gen_l = np.maximum(min(kmax_left, k_gentle), 1.05 * k_base)
    gen_r = np.maximum(min(kmax_right, k_gentle), -1.05 * k_base)

    def curv_cost(j, ax, ay, bx, by, cx, cy):
        """1e3 (+ the relative excess) where the curve at station j is sharper than the car can turn;
        v_gentle: GENTLE_COST (+ the excess) where it is sharper than the car turns at that speed"""
        kap = kappa(ax, ay, bx, by, cx, cy)
        over = np.maximum(kap - lim_l[j], 0.0) / lim_l[j] + np.maximum(-kap - lim_r[j], 0.0) / lim_r[j]
        if k_gentle <= 0.0:
            return np.where(over > 0.0, 1e3 * (1.0 + over), 0.0)
        soft = np.maximum(kap - gen_l[j], 0.0) / gen_l[j] + np.maximum(-kap - gen_r[j], 0.0) / gen_r[j]
        return np.where(over > 0.0, 1e3 * (1.0 + over), np.where(soft > 0.0, GENTLE_COST * (1.0 + soft), 0.0))

    # station 0 is the car; the point one station behind it continues the car's heading
    k0 = int(np.argmin(np.abs(offs - start_offset)))
    tx, ty = np.cos(path[0, 2]), np.sin(path[0, 2])
    o_back = offs[k0] - start_slope * L * ds
    bx0 = path[0, 0] - L * ds * tx + o_back * nx[0]
    by0 = path[0, 1] - L * ds * ty + o_back * ny[0]
    J = np.full((K, K), INF)                                                   # J[k_prev, k_cur]
    J[k0, :] = edge(0)[k0] + curv_cost(0, bx0, by0, SX[0, k0], SY[0, k0], SX[1], SY[1])
    backs = []
    for j in range(1, len(sta) - 1):
        cc = curv_cost(j, SX[j - 1][:, None, None], SY[j - 1][:, None, None], SX[j][None, :, None],
                       SY[j][None, :, None], SX[j + 1][None, None, :], SY[j + 1][None, None, :])
        tot = J[:, :, None] + cc                                               # (kp, k, kn)
        bp = np.argmin(tot, axis=0)                                            # (k, kn)
        J = np.take_along_axis(tot, bp[None], axis=0)[0] + edge(j)
        backs.append(bp)
    kp, kc = np.unravel_index(int(np.argmin(J)), J.shape)
    best = float(J[kp, kc])
    ks = [kc, kp]
    for bp in reversed(backs):
        ks.append(int(bp[ks[-1], ks[-2]]))
    ks = ks[::-1]                                                              # one per station
    out = np.interp(np.arange(M), sta[:len(ks)], offs[ks])
    n = len(ks)
    px, py = SX[np.arange(n), ks], SY[np.arange(n), ks]
    kap = np.zeros(n)
    kap[1:-1] = kappa(px[:-2], py[:-2], px[1:-1], py[1:-1], px[2:], py[2:])
    kap[0] = kappa(bx0, by0, px[0], py[0], px[1], py[1])
    if info is not None and ay > 0.0:
        sharper = np.abs(kap) > 1.05 * np.abs(k_base[:n]) + 0.02
        info['d'] = sta[:n] * ds
        info['v_lim'] = np.where(sharper, np.sqrt(ay / np.maximum(np.abs(kap), 1e-6)), np.inf)
    if k_gentle > 0.0:
        # "free and drivable" as without v_gentle: the plan's cost without what the gentle limit added
        jj = np.arange(n - 1)
        hard = (np.maximum(kap[jj] - lim_l[jj], 0.0) + np.maximum(-kap[jj] - lim_r[jj], 0.0)) > 0.0
        soft = np.maximum(kap[jj] - gen_l[jj], 0.0) / gen_l[jj] + np.maximum(-kap[jj] - gen_r[jj], 0.0) / gen_r[jj]
        best -= float(np.sum(np.where(~hard & (soft > 0.0), GENTLE_COST * (1.0 + soft), 0.0)))
    return out, best < 1e3


class MapObstacles:
    """
    Added: what the obstacle grid knows besides the newest scan.
    scan_to_grid only trusts space the scan has seen empty, so the gap behind/inside an obstacle on the
    apex of a hairpin stays blocked until the car is through the turn (bag wobble_1103_1647: the inside
    line looked impossible from the entry straight, then possible 1.7 m before the obstacle -- too late).
    Here the static map (the particle filter's /map) says where the walls are, so unseen cells are free
    unless the map has a wall there, and a short memory keeps the obstacles that are not in the map:
      - every scan return not on a map wall counts as a hit; hits fade by `decay` per scan and a cell is
        an obstacle while it has >= hit_thresh (one stray return is not enough, a stationary box is)
      - cells a beam has passed through are cleared (moved obstacles, floor returns seen from closer)
      - a return is assumed to be the front of a box `depth` m deep along the beam (its back is unseen)
    Map layout as nav_msgs/OccupancyGrid: cell (r, c) covers x >= ox + c*res, y >= oy + r*res.
    """
    def __init__(self, wall, res, ox, oy, wall_margin=0.15, decay=0.8, hit_thresh=1.5, mem_range=3.0,
                 depth=0.3):
        self.wall = np.asarray(wall, dtype=bool)             # wall or unknown
        self.res, self.ox, self.oy = float(res), float(ox), float(oy)
        self.wall_dist = (distance_transform_edt(~self.wall) * self.res).astype(np.float32)
        self.mem = np.zeros(self.wall.shape, dtype=np.float32)
        self.wall_margin, self.decay, self.hit_thresh = wall_margin, decay, hit_thresh
        self.mem_range, self.depth = mem_range, depth
        self._sd = None    # (signed distance to the walls' surface, its gradient x, y), made at the first scan_yaw

    def scan_yaw(self, ranges, angles, lx, ly, yaw, r_min=1.5, r_max=10.0, band=0.6, huber=0.15, iters=3,
                 limit=0.14, min_returns=30):
        """
        Added: the heading error of the pose a scan is drawn with, from the scan itself. [rad] to add to yaw
        (the scan turned about the laser at lx, ly) so that its wall returns lie on the map's walls, and the
        number of returns used.
        The pose's heading is off by 2-3 deg rms at speed (up to 5-7 deg for a scan or two), and what the
        scan sees r m ahead is drawn r x that to the side: 0.3-0.6 m at 5-9 m. Bag run_1205_200613, T 277: a
        box standing 0.5-0.95 m left of the raceline was drawn ON it from 5.5 m, the detour went left, then
        right, and the car hit it at 6 m/s. Smoothing the heading with the gyro did not help (the error is
        slow, not jitter). The walls next to the box are off by the same angle, and the map says where they
        are: least squares over the returns within `band` of a wall, of the signed distance to the wall's
        surface against a rotation, `iters` times, far returns weighing more (they move more per degree).
        Standing boxes of 5 bags followed from 10 m in (their place = where they are seen from under 3 m),
        sideways error from 3-10 m: 0.20 -> 0.11, 0.28 -> 0.26, 0.24 -> 0.21, 0.31 -> 0.26, 0.33 -> 0.22 m rms;
        the box above 0.25 -> 0.11 (largest 0.65 -> 0.18). 0.9 ms per scan.
        Not corrected: fewer than min_returns usable returns (0 is returned).
        """
        if self._sd is None:
            sd = (distance_transform_edt(~self.wall) - distance_transform_edt(self.wall)) * self.res
            sd = np.where(sd > 0, sd - 0.5 * self.res, sd + 0.5 * self.res).astype(np.float32)
            gy, gx = np.gradient(sd, self.res)
            self._sd = (sd, gx.astype(np.float32), gy.astype(np.float32))
        SD, GX, GY = self._sd
        ok = np.isfinite(ranges) & (ranges > r_min) & (ranges < r_max)
        r, a = ranges[ok], angles[ok]
        eps, n_use = 0.0, 0
        for _ in range(iters):
            b = yaw + eps + a
            c = np.floor((lx + r * np.cos(b) - self.ox) / self.res).astype(np.int32)
            rr = np.floor((ly + r * np.sin(b) - self.oy) / self.res).astype(np.int32)
            ins = (rr >= 0) & (rr < SD.shape[0]) & (c >= 0) & (c < SD.shape[1])
            sd, gx, gy = np.zeros(len(r)), np.zeros(len(r)), np.zeros(len(r))
            sd[ins], gx[ins], gy[ins] = SD[rr[ins], c[ins]], GX[rr[ins], c[ins]], GY[rr[ins], c[ins]]
            g = r * (-gx * np.sin(b) + gy * np.cos(b))          # d(signed distance) / d(eps)
            use = ins & (np.abs(sd) < band) & (np.abs(g) > 0.3 * r)   # near a wall that a rotation moves it across
            n_use = int(use.sum())
            if n_use < min_returns:
                return 0.0, n_use
            w = np.where(np.abs(sd[use]) < huber, 1.0, huber / np.maximum(np.abs(sd[use]), 1e-6))
            eps = float(np.clip(eps - np.sum(w * sd[use] * g[use]) / max(float(np.sum(w * g[use] ** 2)), 1e-6),
                                -limit, limit))
        return eps, n_use

    @classmethod
    def from_occupancy_grid(cls, msg, **kw):
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        return cls((data >= 50) | (data < 0), info.resolution, info.origin.position.x,
                   info.origin.position.y, **kw)

    def _cells(self, x, y):
        c = np.floor((x - self.ox) / self.res).astype(np.int32)
        r = np.floor((y - self.oy) / self.res).astype(np.int32)
        ok = (r >= 0) & (r < self.wall.shape[0]) & (c >= 0) & (c < self.wall.shape[1])
        return r, c, ok

    def update(self, ranges, angles, range_min, px, py, yaw, lidar_offset):
        """one scan, taken at pose (px, py, yaw)"""
        lx, ly = px + lidar_offset * np.cos(yaw), py + lidar_offset * np.sin(yaw)
        valid = np.isfinite(ranges) & (ranges > max(range_min, 0.1))
        self.mem *= self.decay
        # clear what the beams passed through (every 2nd beam, 0.1 m steps, stop 0.15 m before the return)
        b = np.arange(0, len(ranges), 2)
        reach = np.where(valid[b], np.minimum(ranges[b], self.mem_range + 0.5), 0.0)
        t = np.arange(0.3, self.mem_range + 0.5, 0.1)
        bi, si = np.nonzero(t[None, :] < reach[:, None] - 0.15)
        r, c, ok = self._cells(lx + t[si] * np.cos(yaw + angles[b[bi]]), ly + t[si] * np.sin(yaw + angles[b[bi]]))
        self.mem[r[ok], c[ok]] = 0.0
        # hits: returns within mem_range that are not part of a map wall
        h = valid & (ranges < self.mem_range)
        r, c, ok = self._cells(lx + ranges[h] * np.cos(yaw + angles[h]), ly + ranges[h] * np.sin(yaw + angles[h]))
        r, c = r[ok], c[ok]
        keep = self.wall_dist[r, c] > self.wall_margin
        cells = np.unique(np.c_[r[keep], c[keep]], axis=0)
        self.mem[cells[:, 0], cells[:, 1]] += 1.0

    def local_grid(self, ranges, angles, range_min, px, py, yaw, lidar_offset, cfg, ahead=0.0, extra=None):
        """same output as scan_to_grid: (dist, ox, oy) around the car, axis-aligned
        extra (added): (K, 2) map points that are blocked as well (where a thing that moves sideways will be)"""
        n, res = cfg.OBS_CELLS, cfg.OBS_RES
        half = 0.5 * n * res
        gx = px + ahead * np.cos(yaw) - half
        gy = py + ahead * np.sin(yaw) - half
        ctr = (np.arange(n) + 0.5) * res
        r = np.floor((gy + ctr - self.oy) / self.res).astype(np.int32)        # map row of each grid row
        c = np.floor((gx + ctr - self.ox) / self.res).astype(np.int32)        # map column of each grid column
        ok_r = (r >= 0) & (r < self.wall.shape[0])
        ok_c = (c >= 0) & (c < self.wall.shape[1])
        rows = np.clip(r, 0, self.wall.shape[0] - 1)[:, None]
        cols = np.clip(c, 0, self.wall.shape[1] - 1)[None, :]
        blocked = self.wall[rows, cols] | (self.mem[rows, cols] >= self.hit_thresh)
        blocked |= ~(ok_r[:, None] & ok_c[None, :])                           # off the map
        if len(ranges):
            lx, ly = px + lidar_offset * np.cos(yaw), py + lidar_offset * np.sin(yaw)
            hit = np.isfinite(ranges) & (ranges > max(range_min, 0.1)) & (ranges < 1.45 * half + abs(ahead))
            rh, ah = ranges[hit], angles[hit]
            wx, wy = lx + rh * np.cos(yaw + ah), ly + rh * np.sin(yaw + ah)
            mr, mc, mok = self._cells(wx, wy)
            on_wall = np.zeros(len(rh), dtype=bool)
            on_wall[mok] = self.wall_dist[mr[mok], mc[mok]] <= self.wall_margin
            # every return blocks its cell; returns off the map walls also the `depth` behind them
            t = np.arange(0.0, self.depth + 1e-9, res)
            ext = np.where(on_wall[:, None], 0.0, t[None, :])                 # (B, S)
            ex = lx + (rh[:, None] + ext) * np.cos(yaw + ah)[:, None]
            ey = ly + (rh[:, None] + ext) * np.sin(yaw + ah)[:, None]
            gc = np.floor((ex - gx) / res).astype(np.int32)
            gr = np.floor((ey - gy) / res).astype(np.int32)
            k = (gr >= 0) & (gr < n) & (gc >= 0) & (gc < n)
            blocked[gr[k], gc[k]] = True
        if extra is not None and len(extra):
            gc = np.floor((extra[:, 0] - gx) / res).astype(np.int32)
            gr = np.floor((extra[:, 1] - gy) / res).astype(np.int32)
            k = (gr >= 0) & (gr < n) & (gc >= 0) & (gc < n)
            blocked[gr[k], gc[k]] = True
        dist = distance_transform_edt(~blocked) * res
        return (dist.astype(np.float32), np.float32(gx), np.float32(gy))


def detour_offsets(wps, px, py, yaw, v, obs, scan, lidar_offset, cfg, opts, prev_bend=None):
    """
    Added: the node's bend_ref without the node (the closed-loop test calls this too). Plans sideways
    offsets along the next opts['lookahead'] m of the waypoints wps, starting at the car's own offset.
    :param scan: (ranges, angles) of the newest scan, for the "in front of the return" check
    :param prev_bend: (first path index, offsets) of the last plan, for opts['consistency']
    :return: path (M, 4), offsets (M,), index of path[0] in wps, True if the plan is free and drivable
    """
    N = len(wps)
    i0 = int(np.argmin(np.hypot(wps[:, 0] - px, wps[:, 1] - py)))
    ds = float(np.mean(np.hypot(np.diff(wps[:50, 0]), np.diff(wps[:50, 1]))))
    M = max(int(opts['lookahead'] / ds), 5)
    path = wps[(i0 + np.arange(M)) % N]
    # the car's own sideways offset from the path, so the bent path starts at the car
    nx, ny = -np.sin(path[0, 2]), np.cos(path[0, 2])
    start = (px - path[0, 0]) * nx + (py - path[0, 1]) * ny
    need = cfg.OBS_RADIUS + opts['extra']
    # finish the detour this far before the obstacle: the distance driven during the delay
    lead = int(round((max(v, 0.0) * opts['lead_time'] + opts['lead_dist']) / ds))
    if not opts.get('curvature', False):
        lx = px + lidar_offset * np.cos(yaw)
        ly = py + lidar_offset * np.sin(yaw)
        # with the map prior the grid already knows what is behind the walls: no visibility check
        view = None if opts.get('map_prior', False) else (scan[0], scan[1], lx, ly, yaw)
        o_path = plan_lateral_offsets(path, obs, cfg, need=need, scan_view=view, start_offset=start,
                                      lead=lead, hold_blind=opts['hold_blind'])
        return path, o_path, i0, True
    prev = None
    if prev_bend is not None and opts.get('consistency', 0.0) > 0.0:
        i_prev, o_prev = prev_bend
        shift = (i0 - i_prev) % N
        prev = np.full(M, np.nan)
        if shift < len(o_prev):
            k = min(M, len(o_prev) - shift)
            prev[:k] = o_prev[shift:shift + k]
    dyaw = np.arctan2(np.sin(yaw - path[0, 2]), np.cos(yaw - path[0, 2]))
    scale = opts.get('curv_scale', 1.0)
    # added (understeer): the tightest turn at the car's speed, as in dynamics()
    v_k = max(float(v), 0.5)
    o_path, ok = plan_lateral_offsets_curv(
        path, obs, cfg, need, start_offset=start, start_slope=float(np.tan(np.clip(dyaw, -1.2, 1.2))),
        kmax_left=scale * float(yaw_rate(v_k, cfg.MAX_STEER, cfg, np)) / v_k,
        kmax_right=scale * -float(yaw_rate(v_k, cfg.MIN_STEER, cfg, np)) / v_k,
        station=opts.get('station', 0.5), lead=lead, hold_blind=opts['hold_blind'], prev=prev,
        w_prev=opts.get('consistency', 0.0), ay=opts.get('ay', 0.0), v=v, info=opts.get('info'),
        station_auto=opts.get('station_auto', False),
        # added (bend_gentle): the waypoints' speed where the car is (the fastest of the next 2 m)
        v_gentle=float(np.max(path[:max(int(2.0 / ds), 1), 3])) if opts.get('gentle', False) else 0.0)
    return path, o_path, i0, ok


def bend_reference(ref, path, o_path):
    """Added: move each reference point sideways by the offset at its distance along path"""
    ds = float(np.mean(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))))
    # distance of every reference point along the path, measured from path[0]
    tx, ty = np.cos(path[0, 2]), np.sin(path[0, 2])
    s0 = (ref[0, 0] - path[0, 0]) * tx + (ref[0, 1] - path[0, 1]) * ty
    s_ref = s0 + np.r_[0.0, np.cumsum(np.hypot(np.diff(ref[:, 0]), np.diff(ref[:, 1])))]
    o_ref = np.interp(s_ref, np.arange(len(path)) * ds, o_path)
    out = np.array(ref, dtype=float)
    out[:, 0] += o_ref * -np.sin(ref[:, 2])
    out[:, 1] += o_ref * np.cos(ref[:, 2])
    return out


def narrow_gap_ahead(path, o_path, obs, cfg, clearance, start=0.3, max_offset=1.0, step=0.1, blind=0.1,
                     map_clear=None):
    """
    Added: distance [m] along path to the first point of the planned (bent) path whose clearance in
    the grid is below `clearance`, or None. Only the part of the path the grid can judge counts: the
    scan stops at the first point where no sideways offset has even `blind` m of clearance (the unseen
    space around a corner is all blocked in the grid -- not a narrow gap). Points closer than `start`
    are where the car already is. wobble_1103_2012: a 0.6 m gap between the inside wall and an
    obstacle at a corner entry, reached at 2.7-2.8 m/s; the front slowdown only acted 0.4 s before
    :param map_clear: (added) f(x, y) -> distance to the walls of the static map. With it a point
        is narrow only if something that is NOT on the map makes it so (the grid's clearance is
        0.15 m below the map's): the raceline itself runs 0.42-0.5 m from the walls at every
        corner, and the car braked for its own track as for a gap between obstacles (0.2 s a lap)
    :return: distance or None, the path's clearance (M,)
    """
    dist, ox, oy = np.asarray(obs[0]), float(obs[1]), float(obs[2])
    n = dist.shape[0]
    M = len(path)
    ds = float(np.mean(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))) if M > 1 else 0.1
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])

    def lookup(px, py):
        c = np.floor((px - ox) / cfg.OBS_RES).astype(int)
        r = np.floor((py - oy) / cfg.OBS_RES).astype(int)
        inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        out = np.full(px.shape, np.nan)
        out[inside] = dist[r[inside], c[inside]]
        return out

    clr = lookup(path[:, 0] + o_path * nx, path[:, 1] + o_path * ny)
    offs = np.arange(-max_offset, max_offset + 1e-9, step)
    best = np.nanmax(lookup(path[:, 0:1] + offs[None, :] * nx[:, None], path[:, 1:2] + offs[None, :] * ny[:, None]),
                     axis=1, initial=-1.0)
    judged = (best >= blind) & np.isfinite(clr)
    stop = int(np.argmin(judged)) if not judged.all() else M     # first point the grid cannot judge
    s = np.arange(M) * ds
    narrow = clr < clearance
    if map_clear is not None:
        narrow &= clr < map_clear(path[:, 0] + o_path * nx, path[:, 1] + o_path * ny) - 0.15
    hit = np.where((s[:stop] >= start) & narrow[:stop])[0]
    return (float(s[hit[0]]) if len(hit) else None), clr


_simulate_jit = jax.jit(simulate, static_argnames=("cfg",))  # for visualization only


# ---------------------------------------------------------------------------
# Added: waypoint loading
# ---------------------------------------------------------------------------
# Waypoints are read from mppi/waypoints/<waypoint_file> (default: <track>.csv, the same
# naming as the MPC lab, so its levine.csv / spielberg.csv can be copied over as is).
# Columns are detected from the header comment, otherwise:
#   >= 4 columns  -> x, y, yaw, v   (MPC-lab format; yaw is recomputed from x, y)
#   2-3 columns   -> x, y           (speed profile built from curvature)
#   f1tenth centerline "# x_m, y_m, w_tr_right_m, w_tr_left_m"             -> x, y (curvature speed)
#   f1tenth raceline   "# s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax"  -> x_m, y_m, vx_mps
# If <track>.csv is missing, the simulator centerline below is used as a fallback.
WAYPOINTS = {
    'levine': dict(fallback='levine_centerline.csv',
                   ccw=True,   # graded run: counter-clockwise
                   v_min=1.5, v_max=4.0, a_lat=3.0, a_lon=3.0),
    'spielberg': dict(fallback='Spielberg_centerline.csv',
                      ccw=None,  # graded run: direction of the centerline
                      v_min=2.0, v_max=6.0, a_lat=4.0, a_lon=3.0),
}
WAYPOINT_SPACING = 0.1  # [m] utils.calc_interpolated_ref_trajectory assumes uniform spacing


def _read_csv(path):
    """numeric rows of a csv (',' ';' or whitespace separated) and its last '#' header line"""
    rows, header = [], ''
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('#'):
                # keep the column-name line (e.g. "x_m, y_m, ..."), not a later free-text comment
                if not re.search(r'\bx_m\b', header):
                    header = line.lstrip('#').strip()
                continue
            if not line:
                continue
            try:
                rows.append([float(s) for s in re.split(r'[,;\s]+', line) if s])
            except ValueError:
                continue  # header line
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows]), header


def detect_columns(path):
    """(x_col, y_col, v_col) of a waypoint csv; v_col None -> speed from curvature"""
    data, header = _read_csv(path)
    names = [h.strip().lower() for h in re.split(r'[,;]', header)]
    if 'x_m' in names and 'y_m' in names:  # f1tenth track files
        v_col = names.index('vx_mps') if 'vx_mps' in names else None
        return names.index('x_m'), names.index('y_m'), v_col
    return 0, 1, (3 if data.shape[1] >= 4 else None)


def parse_a_lat_zones(text):
    """added: 'S0-S1:A_LAT[,S0-S1:A_LAT...]' -> [(s0, s1, a_lat), ...] ([m] along the waypoints; S1 < S0 = over the
    start line)"""
    zones = []
    for part in str(text or '').replace(' ', '').split(','):
        if part:
            span, val = part.split(':')
            s0, s1 = span.split('-')
            zones.append((float(s0), float(s1), float(val)))
    return zones


def zone_limits(n, length, a_lat, v_min, zones):
    """added: the cornering limit and the lowest speed per waypoint. In a zone (s0, s1, a) the limit is a and
    the lowest speed is v_min x sqrt(a / a_lat): the corner speeds of the zone are that fraction of what they
    are with a_lat, the tightest corner included (v_min alone would hold it at the speed it had)"""
    a_arr, lo = np.full(n, float(a_lat)), np.full(n, float(v_min))
    s_pts = np.arange(n) * (length / n)
    for s0, s1, a in zones:
        inz = ((s_pts - s0) % length) <= ((s1 - s0) % length)
        a_arr[inz] = a
        lo[inz] = v_min * np.sqrt(min(a / a_lat, 1.0))
    return a_arr, lo


def load_waypoints(path, x_col=0, y_col=1, v_col=None, ccw=None,
                   v_min=1.5, v_max=6.0, a_lat=3.0, a_lon=3.0, ds=WAYPOINT_SPACING, a_lat_zones=(), **_):
    """
    Load a closed track, resample it uniformly, fix its direction and give it yaw and speed.
    :return: (N, 4) array of [x, y, yaw, v]
    """
    data, _ = _read_csv(path)
    xy = data[:, [x_col, y_col]]
    v = data[:, v_col] if v_col is not None else None

    # drop duplicated points (nearest_point divides by segment length)
    keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]
    xy = xy[keep]
    v = v[keep] if v is not None else None
    if np.linalg.norm(xy[0] - xy[-1]) < 1e-3:  # closing point
        xy = xy[:-1]
        v = v[:-1] if v is not None else None

    # resample uniformly along the closed loop
    xy_c = np.vstack([xy, xy[:1]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy_c, axis=0), axis=1))]
    n = int(s[-1] / ds)
    s_new = np.linspace(0.0, s[-1], n, endpoint=False)
    x = np.interp(s_new, s, xy_c[:, 0])
    y = np.interp(s_new, s, xy_c[:, 1])
    if v is not None:
        v = np.interp(s_new, s, np.r_[v, v[:1]])
    ds_real = s[-1] / n

    # driving direction (shoelace: positive area = counter-clockwise)
    if ccw is not None:
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        if (area > 0) != ccw:
            x, y = x[::-1].copy(), y[::-1].copy()
            v = v[::-1].copy() if v is not None else None

    # heading from central differences
    yaw = np.arctan2(np.roll(y, -1) - np.roll(y, 1), np.roll(x, -1) - np.roll(x, 1))

    if v is None:
        # speed profile from curvature: v = sqrt(a_lat / |kappa|), then accel / decel limits
        dyaw = np.arctan2(np.sin(np.roll(yaw, -1) - yaw), np.cos(np.roll(yaw, -1) - yaw))
        kappa = dyaw / ds_real
        win = max(1, int(1.0 / ds_real))  # ~1 m circular moving average
        kappa = np.convolve(np.r_[kappa[-win:], kappa, kappa[:win]],
                            np.ones(2 * win + 1) / (2 * win + 1), mode='same')[win:-win]
        # (added: a_lat_zones, stretches with their own cornering limit; none = as before)
        a_arr, v_lo = zone_limits(len(kappa), s[-1], a_lat, v_min, a_lat_zones)
        v = np.sqrt(a_arr / np.maximum(np.abs(kappa), 1e-3))
        v = np.clip(v, v_lo, v_max)
        N = len(v)
        for _ in range(2):  # twice around the loop so the limits wrap
            for i in range(1, 2 * N):  # forward: acceleration limit
                j, k = i % N, (i - 1) % N
                v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * a_lon * ds_real))
            for i in range(2 * N - 2, -1, -1):  # backward: braking limit
                j, k = i % N, (i + 1) % N
                v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * a_lon * ds_real))
        v = np.clip(v, v_lo, v_max)
    return np.column_stack([x, y, yaw, v])


class MPPI(Node):
    """
    Implement Kinematic MPPI on the car
    This is just a template, you are free to implement your own node!
    """
    def __init__(self):
        super().__init__('mppi_node')
        # launch/levine_launch.py sets track:=levine, launch/spielberg_launch.py track:=spielberg
        self.declare_parameter('track', 'levine')
        track = self.get_parameter('track').value

        # TODO: create ROS subscribers and publishers
        #       use MPPI as a tracker (similar to pure pursuit)
        # TODO: load the waypoints of `track` from the package's installed waypoints/ folder:
        #       os.path.join(get_package_share_directory('mppi'), 'waypoints', <your csv>)
        #       (ament_index_python.packages). A path like /home/you/... only exists on your laptop.
        # ---- sim or real car: one switch, different defaults (same scheme as the MPC lab) ----
        self.declare_parameter('use_sim', True)  # True = simulator (default, autograder), False = real car
        self.use_sim = bool(self.get_parameter('use_sim').value)
        if self.use_sim:
            default_odom_topic = '/ego_racecar/odom'  # simulator ground-truth odometry (pose + speed)
            default_speed_scale = 1.0                 # full speed profile of the csv
        else:
            default_odom_topic = '/pf/pose/odom'      # particle filter pose on the car
            default_speed_scale = 0.5                 # start at half speed on the car
        self.get_logger().info(f'mode: {"SIM" if self.use_sim else "REAL CAR"}')
        self.declare_parameter('odom_topic', default_odom_topic)
        self.declare_parameter('speed_topic', '/odom')   # real car only: VESC odometry (has the speed)
        self.declare_parameter('drive_topic', '/drive')
        self.declare_parameter('waypoint_file', '')      # '' -> waypoints/<track>.csv
        self.declare_parameter('speed_scale', default_speed_scale)  # scales the speed profile
        self.declare_parameter('max_speed', float(MPPIConfig.MAX_SPEED))  # MPPI speed cap [m/s]
        # steering limit [rad], +- (the real car's servo range can be smaller than the sim's 0.4189)
        self.declare_parameter('max_steer', float(MPPIConfig.MAX_STEER))
        # added: per-side limits [rad, > 0] for a servo whose range is not centered on straight
        # (steering > 0 = left). < 0 = use max_steer for that side
        self.declare_parameter('max_steer_left', -1.0)
        self.declare_parameter('max_steer_right', -1.0)
        self.declare_parameter('num_samples', int(MPPIConfig.T))  # T: lower it if the car's CPU is slow
        # added: how far the rollouts look: horizon steps of dt [s] each (20 x 0.05 = 1.0 s). The local
        # obstacle grid is obs_cells x 5 cm around the car: a rollout beyond it sees no obstacles
        self.declare_parameter('horizon', int(MPPIConfig.H))
        self.declare_parameter('dt', float(MPPIConfig.DT))
        self.declare_parameter('obs_cells', int(MPPIConfig.OBS_CELLS))
        self.declare_parameter('visualize', False)  # rollouts in RViz: debugging / sim video only
        # with visualize: how many sampled rollouts to draw (0 = none: only the reference, the plan
        # and the detour; 50 rollouts at every step made Foxglove lag on the car, 2026-12-05)
        self.declare_parameter('visualize_samples', 0)
        # latency compensation: predict the state forward by the control delay before planning.
        # -1.0 = automatic (measured time of one control step), 0.0 = off, > 0 = fixed delay [s]
        self.declare_parameter('latency_comp', -1.0)
        # True: replay the commands sent during the last latency_comp s; False: hold the last one
        self.declare_parameter('latency_history', False)
        # added: the delay has two parts that are not predicted the same way.
        #   latency_comp  the commands sent in the last latency_comp s have not reached the pose yet: replayed
        #                 in order (the pose's age when the step starts + command -> the car turns)
        #   latency_hold  after that the car keeps the last command until this step's one is out: held for
        #                 latency_hold s more (the time one step takes). -1 = the measured step time
        # 0 (default) = one number for both, as before. With one number, more of it replays commands the
        # pose has already answered: 0.19 -> 0.26 on the car (bag run_1202_124859) doubled the wobble.
        # Measured in the bags of 2026-11-30 / 12-02: fused pose 0.015 s old, pose stamp -> command out
        # 0.084-0.099 s with h2h (0.070 without), command -> servo 0.004 s, servo -> yaw rate like a delay
        # of 0.12-0.15 s (0.07 s + a first-order lag of 0.08-0.10 s)
        self.declare_parameter('latency_hold', 0.0)
        # speed command while accelerating: v + a0 * accel_lead_time (README: v + a0 * DT).
        # The simulator's speed controller is proportional (gain ~4.76 when speeding up), so
        # v + a0*DT only gives ~0.7 m/s^2; 0.21 s (= 1/4.76) gives the planned acceleration.
        self.declare_parameter('accel_lead_time', float(MPPIConfig.DT))
        # added: the same for braking, v + a0 * brake_lead_time (default DT = the original). On the car
        # (wobble_1103_1910) DT turned a planned -1.2 m/s^2 into a command only 0.06 m/s under the speed:
        # measured -0.23 m/s^2, so the car could not slow down for the corners
        self.declare_parameter('brake_lead_time', float(MPPIConfig.DT))
        self.declare_parameter('speed_cmd_predicted', False)   # see where the drive message is built
        self.declare_parameter('steer_rate', 0.0)   # [rad/s] how fast the wheels turn; 0 = at once (latency prediction)
        self.steer_act, self.steer_act_t = None, 0.0
        # added: MPPI weights / sampling as ROS parameters (defaults = MPPIConfig)
        self.declare_parameter('Q', list(MPPIConfig.Q))
        self.declare_parameter('Qf', list(MPPIConfig.Qf))
        self.declare_parameter('R', list(MPPIConfig.R))
        self.declare_parameter('Rd', list(MPPIConfig.Rd))
        self.declare_parameter('lambda', float(MPPIConfig.LAMBDA))
        self.declare_parameter('ess_target', float(MPPIConfig.ESS_TARGET))  # > 0: adaptive lambda
        self.declare_parameter('u_std', list(MPPIConfig.U_STD))
        # added: the limits of MPPI's acceleration [m/s^2] (MPPIConfig.MAX_ACCEL / MIN_ACCEL, +-3.0). The speed
        # command is v + a * accel_lead_time / brake_lead_time (0.2 s): +-3 is 0.6 m/s from the car's speed.
        # Bags run_1206_121644 / 123019: the car does 3.1-3.3 m/s^2 both ways whatever the command (also with
        # the command 5 m/s under its speed), which is the VESC's default speed ramp (25000 ERPM/s / 7591).
        self.declare_parameter('accel_max', float(MPPIConfig.MAX_ACCEL))
        self.declare_parameter('accel_min', float(MPPIConfig.MIN_ACCEL))
        # added: a cost on steering beyond what the model's tyres turn into yaw rate (MPPIConfig.STEER_SAT_PENALTY).
        # 0 = off. NOT driven on the car; scripts/closed_loop_bench.py is where it was tried
        self.declare_parameter('steer_sat_penalty', 0.0)
        self.declare_parameter('steer_sat_ay', float(MPPIConfig.STEER_SAT_AY))
        # added: waypoint direction. 'auto' = the track table (levine -> counter-clockwise, the
        # graded direction), 'keep' = as recorded in the csv, 'ccw' / 'cw' = force
        self.declare_parameter('waypoint_direction', 'auto')
        # added: the curvature speed profile as parameters (defaults = the track table, so the sim and the
        # autograder are unchanged): v = clip(sqrt(a_lat / |kappa|), v_min, v_max), accel / brake <= a_lon,
        # then x speed_scale (so with speed_scale 1 these are what the car gets) [m/s, m/s^2]
        opts = dict(WAYPOINTS.get(track, WAYPOINTS['levine']))
        for k in ('v_min', 'v_max', 'a_lat', 'a_lon'):
            self.declare_parameter(k, float(opts[k]))
            opts[k] = float(self.get_parameter(k).value)
        # added: stretches of the lap with their own cornering limit, 'S0-S1:A_LAT,...' [m along the waypoints,
        # m/s^2] ('' = none). The three corners before the last hairpin of final_track (s 52-61, R 0.84-1.02 m,
        # the car's steering limit): with a_lat 3.7 the rest of the lap is fast and the car runs wide there.
        # In a zone the lowest speed goes down with it (zone_limits)
        self.declare_parameter('a_lat_zones', '')
        opts['a_lat_zones'] = parse_a_lat_zones(self.get_parameter('a_lat_zones').value)

        # ---- waypoints ----
        wp_dir = os.path.join(get_package_share_directory('mppi'), 'waypoints')
        direction = str(self.get_parameter('waypoint_direction').value).lower()
        if direction in ('keep', 'ccw', 'cw'):
            opts['ccw'] = {'keep': None, 'ccw': True, 'cw': False}[direction]
        wp_path = os.path.join(wp_dir, self.get_parameter('waypoint_file').value or f'{track}.csv')
        if not os.path.isfile(wp_path):
            self.get_logger().warn(f'{wp_path} not found, using {opts["fallback"]}')
            wp_path = os.path.join(wp_dir, opts['fallback'])
        x_col, y_col, v_col = detect_columns(wp_path)
        self.waypoints = load_waypoints(wp_path, x_col, y_col, v_col, **opts)
        # per waypoint, for the lines of a line set (index-aligned with these waypoints)
        self.a_lat_wp, self.v_min_wp = zone_limits(
            len(self.waypoints), len(self.waypoints) * WAYPOINT_SPACING, opts['a_lat'], opts['v_min'], opts['a_lat_zones'])
        if opts['a_lat_zones']:
            self.get_logger().info('a_lat zones: ' + ', '.join(
                f's {z0:.1f}-{z1:.1f} m a_lat {az:.2f} (lowest speed {opts["v_min"] * np.sqrt(min(az / opts["a_lat"], 1.0)):.2f} m/s)'
                for z0, z1, az in opts['a_lat_zones'])
                + f'; elsewhere a_lat {opts["a_lat"]:.2f}; speeds now {self.waypoints[:, 3].min():.2f}-{self.waypoints[:, 3].max():.2f} m/s')
        # added: drive another line of a line set (scripts/make_apex_lines.py) instead of the
        # raceline itself, e.g. the defender's early-apex line, in all corners or in some. For
        # opponents in the simulator: a car that covers the inside of exactly the corner under test.
        self.declare_parameter('line_set', '')        # json in waypoints/ ('' = the waypoint file as it is)
        self.declare_parameter('line_key', 'defend')  # 'defend' (early apex) or 'attack' (late apex)
        self.declare_parameter('line_corners', '')    # 'tight_mid' or 'a,b': only there ('' = every corner)
        if self.get_parameter('line_set').value:
            ls = lines_lib.load_line_set(os.path.join(wp_dir, self.get_parameter('line_set').value))
            d = np.array(ls[self.get_parameter('line_key').value], dtype=float)
            only = [c for c in str(self.get_parameter('line_corners').value).split(',') if c]
            if only:
                s_ls, keep = np.arange(len(d)) * ls['ds'], np.zeros(len(d), dtype=bool)
                for c in ls['corners']:
                    if c['name'] in only:
                        a = min(c['s_defend'], c['s_split'], key=lambda q: (q - c['s_apex']) % (len(d) * ls['ds']))
                        b = max(c['s_end'], c.get('s_defend_end', c['s_end']), key=lambda q: (q - c['s_apex']) % (len(d) * ls['ds']))
                        keep |= (s_ls - a) % (len(d) * ls['ds']) <= (b - a) % (len(d) * ls['ds'])
                d = np.where(keep, d, 0.0)
            self.waypoints = lines_lib.make_waypoints(
                self.waypoints[:, :2], lines_lib.fit_offsets(d, len(self.waypoints)),
                a_lat=opts['a_lat'], a_lon=opts['a_lon'], v_min=opts['v_min'], v_max=opts['v_max'])
            self.get_logger().info(f"line '{self.get_parameter('line_key').value}' of {self.get_parameter('line_set').value}"
                                   f"{' in ' + ', '.join(only) if only else ''}: up to {np.abs(d).max():.2f} m from the raceline")
        self.waypoints[:, 3] *= float(self.get_parameter('speed_scale').value)
        # added: drive one stretch of the lap slower, [from station, to station, factor] (empty =
        # no). For an opponent in the simulator that is slower on the straight before a corner
        # and as fast as the ego in it: the car a faster ego finds itself behind at the braking point.
        self.declare_parameter('slow_zone', [0.0])
        zone = list(self.get_parameter('slow_zone').value)
        if len(zone) == 3:
            n_wp, ds_wp = len(self.waypoints), WAYPOINT_SPACING
            s_wp, lap = np.arange(n_wp) * ds_wp, n_wp * ds_wp
            v = self.waypoints[:, 3]
            v[(s_wp - zone[0]) % lap <= (zone[1] - zone[0]) % lap] *= zone[2]
            for _ in range(2):      # and into / out of it with the acceleration the profile has elsewhere
                for i in range(1, 2 * n_wp):
                    v[i % n_wp] = min(v[i % n_wp], np.sqrt(v[(i - 1) % n_wp] ** 2 + 2.0 * opts['a_lon'] * ds_wp))
                for i in range(2 * n_wp - 2, -1, -1):
                    v[i % n_wp] = min(v[i % n_wp], np.sqrt(v[(i + 1) % n_wp] ** 2 + 2.0 * opts['a_lon'] * ds_wp))
        # added: stand still until this time (unix seconds; 0 = go at once). The simulator's cars
        # get the same value from the launch file and so set off in the same instant, whichever
        # controller was up first.
        self.declare_parameter('start_time', 0.0)
        self.start_time = float(self.get_parameter('start_time').value)
        # ... and again after every /sim/restart (a unix time): the cars have been put back on
        # their start poses and set off at that time plus this node's start_offset [s]. For
        # replaying one corner over and over (scripts/sb_replay.py).
        self.declare_parameter('start_offset', 0.0)
        self.restart_sub = self.create_subscription(Float64, '/sim/restart', self.restart_callback, 1)
        self.get_logger().info(f"track '{track}': {len(self.waypoints)} waypoints from {wp_path} "
                               f"(speed {'from csv' if v_col is not None else 'from curvature'}), "
                               f"v_ref in [{self.waypoints[:, 3].min():.1f}, {self.waypoints[:, 3].max():.1f}] m/s")

        # ---- topics ----
        qos = QoSProfile(depth=1)  # only the newest pose matters
        self.odom_sub = self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.odom_callback, qos)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, self.get_parameter('drive_topic').value, 1)
        self.vis_pub = self.create_publisher(MarkerArray, '/mppi/visualization', 1)
        # real car: the particle filter's odometry has the pose but its speed is ~0,
        # so the speed comes from the VESC odometry. In sim /ego_racecar/odom has both
        # (and the autograder only allows /ego_racecar/odom, /tf, /scan, /initialpose).
        self.measured_speed = None
        if not self.use_sim:
            self.speed_sub = self.create_subscription(
                Odometry, self.get_parameter('speed_topic').value, self.speed_callback, qos)
        # ---- added: safety on the real car. All off by default (simulator, autograder: unchanged) ----
        # deadman: the car only drives while this joy button is held (8 = left trigger on the car's
        # 8BitDo pad, as follow_node). Released, or no /joy message for deadman_timeout: speed 0.
        # The car's ackermann_mux passes /drive without any button, so this is the only one.
        self.declare_parameter('deadman_button', -1)    # -1 = no deadman
        self.declare_parameter('joy_topic', '/joy')
        self.declare_parameter('deadman_timeout', 0.3)  # [s]
        # no pose for this long while driving -> speed 0 is sent until poses come again (0 = off).
        # Without it the last command stays in force when the localization stops.
        self.declare_parameter('pose_timeout', 0.0)     # [s]
        # stand still while the pose is further than this from the raceline (0 = off): a raceline
        # made on another map, or a particle filter that has not been given its start pose
        self.declare_parameter('max_line_dist', 0.0)    # [m]
        self.joy = None           # (time.monotonic() of the newest /joy, deadman button held)
        self.hold_why = ''        # why the car is held at speed 0 right now ('' = it may drive)
        self.pose_lost = False
        self.last_done = None     # time.perf_counter() when the last command was sent
        if int(self.get_parameter('deadman_button').value) >= 0:
            # (queue of ONE, like the pose: with a queue of 10 and a control step that is longer than the
            # 50 ms between two /joy messages, the node reads one message per step and the queue stays
            # full: the button it looks at is 10 messages old. Bags race3_0001-0005, 60-110 ms per
            # step: speed 0 was commanded 0.5-0.7 s after the deadman was released, at up to 6 m/s;
            # the 0.3 s timeout never fires either, since old messages keep arriving.)
            self.joy_sub = self.create_subscription(Joy, self.get_parameter('joy_topic').value, self.joy_callback,
                                                    QoSProfile(depth=1))
            self.get_logger().info(f'deadman: hold joy button {self.get_parameter("deadman_button").value} '
                                   f'({self.get_parameter("joy_topic").value}) to drive')
        if float(self.get_parameter('pose_timeout').value) > 0.0:
            self.watchdog_timer = self.create_timer(0.1, self.watchdog)

        self.config = MPPIConfig()
        self.U = jnp.zeros((self.config.H, self.config.NU))  # mean control sequence
        # random keys made once up front, as numpy: a jax.random.split every step is its own
        # GPU op (~5 ms on the car). 2^16 keys last ~1 h at 20 Hz, then they repeat
        self.keys = np.asarray(jax.random.split(jax.random.PRNGKey(0), 1 << 16))
        self.key_i = 0
        self.key = self.keys[0]  # for the warm-up compiles

        # jax.jit compiles mppi_step for every distinct config (it is a static argument), which
        # takes seconds: the warm-up compile runs once at the end of __init__, with the final
        # config (defaults + the ROS-parameter overrides below + obstacle avoidance)

        # added: ROS-parameter overrides of the config
        max_steer = abs(float(self.get_parameter('max_steer').value))
        steer_left = float(self.get_parameter('max_steer_left').value)
        steer_right = float(self.get_parameter('max_steer_right').value)
        steer_left = steer_left if steer_left >= 0.0 else max_steer
        steer_right = steer_right if steer_right >= 0.0 else max_steer
        # yaw_gain: how much of the yaw rate of the bicycle model (v tan(delta) / wheelbase) the
        # car really turns with. The model in MPPI's rollouts and in the latency prediction is
        # that kinematic one; the simulated car turns 0.87 of it when it corners near the limit
        # (understeer). Without delay MPPI corrects that 100 times a second and nobody notices.
        # With the car's 0.19 s of delay it plans as if it turned 13 % more than it does, and
        # ends 0.4-0.6 m wide at every corner. As a longer wheelbase in the model: WB / yaw_gain.
        self.declare_parameter('yaw_gain', 1.0)
        yaw_gain = float(np.clip(self.get_parameter('yaw_gain').value, 0.5, 1.5))
        # added: the same per side, on top of yaw_gain: left (steering > 0) / right turns as measured
        # at low speed, driven radius against wheelbase / tan(steering command). In the rollouts,
        # the latency prediction and the detour planner's tightest turn per side
        self.declare_parameter('yaw_gain_left', 1.0)
        self.declare_parameter('yaw_gain_right', 1.0)
        gain_left = float(np.clip(self.get_parameter('yaw_gain_left').value, 0.5, 1.5))
        gain_right = float(np.clip(self.get_parameter('yaw_gain_right').value, 0.5, 1.5))
        # added: understeer. yaw rate = gain * v tan(delta) / (WB + understeer_k v^2) [understeer_k: rad per
        # m/s^2], and with understeer_ay [m/s^2] the lateral acceleration of that saturates: a_y =
        # understeer_ay tanh(a_y / understeer_ay). 0 = off, each. Fit of 11 bags (race3_0001-0005, final_run1
        # of 2026-11-30, test_NAME / understeer of 2026-12-02, by hand radius_041, grip_left,
        # grip_large_servo): understeer_k 0.009, understeer_ay 5.4, yaw_gain_left 1.33, yaw_gain_right 1.18
        # (the four go together; leaving one bag out: 0.0087-0.0096, 5.33-5.45). Model yaw rate / measured:
        # the constant gains 1.3-1.75 at 2-4 m/s with more than 0.2 rad of steering (corners) and 1.6 at
        # 6 m/s on the straights; this 0.88-1.00.
        # A first try, understeer_k 0.016 alone from the corners of 2026-11-30, said the car turns 0.44 x
        # the bicycle model at 6 m/s; on the straights (small angles) it turns 0.60-0.73 x. MPPI steered
        # 1.4-1.9 x too much there: bag `understeer`, the wobble grew to +-2.5 rad/s in 1.5 s at 6 m/s and
        # the car spun. In the rollouts, the latency prediction and the detour planner's tightest turn
        self.declare_parameter('understeer_k', 0.0)
        self.declare_parameter('understeer_ay', 0.0)
        understeer_k = float(np.clip(self.get_parameter('understeer_k').value, 0.0, 0.05))
        understeer_ay = max(float(self.get_parameter('understeer_ay').value), 0.0)
        overrides = dict(MAX_SPEED=float(self.get_parameter('max_speed').value),
                         WB=MPPIConfig.WB / yaw_gain,
                         UNDERSTEER_K=understeer_k,
                         UNDERSTEER_AY=understeer_ay,
                         YAW_GAIN_LEFT=gain_left,
                         YAW_GAIN_RIGHT=gain_right,
                         MAX_STEER=steer_left,
                         MIN_STEER=-steer_right,
                         T=int(self.get_parameter('num_samples').value),
                         H=int(self.get_parameter('horizon').value),
                         DT=float(self.get_parameter('dt').value),
                         OBS_CELLS=int(self.get_parameter('obs_cells').value),
                         Q=tuple(float(q) for q in self.get_parameter('Q').value),
                         Qf=tuple(float(q) for q in self.get_parameter('Qf').value),
                         R=tuple(float(q) for q in self.get_parameter('R').value),
                         Rd=tuple(float(q) for q in self.get_parameter('Rd').value),
                         LAMBDA=float(self.get_parameter('lambda').value),
                         ESS_TARGET=float(self.get_parameter('ess_target').value),
                         U_STD=tuple(float(q) for q in self.get_parameter('u_std').value),
                         MAX_ACCEL=float(self.get_parameter('accel_max').value),
                         MIN_ACCEL=float(self.get_parameter('accel_min').value),
                         STEER_SAT_PENALTY=max(float(self.get_parameter('steer_sat_penalty').value), 0.0),
                         STEER_SAT_AY=float(self.get_parameter('steer_sat_ay').value))
        if any(getattr(self.config, k) != val for k, val in overrides.items()):
            self.config = dataclasses.replace(self.config, **overrides)
            self.U = jnp.zeros((self.config.H, self.config.NU))
        self.get_logger().info(f'steering limits: left {self.config.MAX_STEER:.3f}, '
                               f'right {-self.config.MIN_STEER:.3f} rad')
        c = self.config
        self.get_logger().info(
            f'model: tightest turn left {c.WB / (c.YAW_GAIN_LEFT * np.tan(c.MAX_STEER)):.2f} m, '
            f'right {c.WB / (c.YAW_GAIN_RIGHT * np.tan(-c.MIN_STEER)):.2f} m '
            f'(yaw gain {yaw_gain:.2f}, left x{c.YAW_GAIN_LEFT:.2f}, right x{c.YAW_GAIN_RIGHT:.2f})'
            + (f'; understeer_k {c.UNDERSTEER_K:.4f}, understeer_ay {c.UNDERSTEER_AY:.1f}: yaw rate x '
               + ', '.join(f'{yaw_rate(vv, 0.02, c, np) / (vv * np.tan(0.02) / MPPIConfig.WB):.2f} at {vv:g} m/s'
                           for vv in (2.0, 4.0, 6.0))
               + ' of the bicycle model for small angles; tightest turn at 4 m/s left '
               f'{4.0 / float(yaw_rate(4.0, c.MAX_STEER, c, np)):.2f} m, right '
               f'{-4.0 / float(yaw_rate(4.0, c.MIN_STEER, c, np)):.2f} m'
               if c.UNDERSTEER_K > 0.0 or c.UNDERSTEER_AY > 0.0 else ''))

        # reference speeds above the speed cap would fight the speed penalty: clip them
        # (raise the cap with the max_speed parameter, e.g. max_speed:=8.0 for an 8 m/s csv)
        self.waypoints[:, 3] = np.clip(self.waypoints[:, 3], 0.0, self.config.MAX_SPEED)

        # added: state for the warm start / covariance bonus
        self.Sigma = _prior_sigma(self.config)
        self.last_t = None    # time [s] of the odom message U was last aligned to
        self.last_xy = None
        self.last_pose_t, self.last_v = None, 0.0   # stamp and speed of the pose before (the pose-jump test)
        self.cold = True
        self.comp_time = 0.0         # EMA of the time one control step takes [s]
        self.last_cmd = (0.0, 0.0)   # last published (acceleration, steering)
        self.cmd_hist = deque(maxlen=64)  # (time.monotonic(), acceleration, steering) per command
        self.last_log = 0.0
        self.last_cb = None   # wall time of the previous control step
        self.max_gap = 0.0    # longest gap between control steps since the last log line

        # ---- added: obstacle avoidance from /scan ----
        self.declare_parameter('avoid_obstacles', False)  # False = original behavior (autograder)
        self.declare_parameter('scan_topic', '/scan')
        # laser position ahead of the odom point [m]: sim = scan_distance_to_base_link in sim.yaml
        self.declare_parameter('lidar_offset', 0.0 if self.use_sim else 0.27)
        self.declare_parameter('steer_std', 0.2)  # wider steering samples so detours get sampled
        # clearance [m] of each footprint circle to the nearest scan point: < obs_radius = collision,
        # < obs_margin = soft penalty. 0.17 covers the car (half width 0.155 m)
        self.declare_parameter('obs_radius', 0.17)
        self.declare_parameter('obs_margin', 0.22)
        # reference speed x factor in [slow_min_factor, 1] from the closest scan return ahead
        self.declare_parameter('slow_near_obstacles', True)
        self.declare_parameter('slow_min_factor', 0.2)
        # half-angle [rad] of the "front" cone for slowing down; wider also catches obstacles
        # the car turns into (in the race2 bag both contacts came in at +40..+60 deg)
        self.declare_parameter('slow_front_angle', 0.3)
        # [m] the factor goes linearly from slow_min_factor at *_stop to 1 at *_free:
        # front = nearest return in the front cone, side = nearest return within +-90 deg
        self.declare_parameter('slow_front_stop', 0.3)
        self.declare_parameter('slow_front_free', 3.0)
        self.declare_parameter('slow_side_stop', 0.2)
        self.declare_parameter('slow_side_free', 0.6)
        # added: True = while the detour planner has a free, drivable plan, the factor comes from the
        # returns within slow_path_width [m] of that plan (by their distance along it), not from the cone
        # ahead and the sides: the car is not slowed by what the plan passes. Bag run_1202_133959: the
        # factor acted in 5.7 % of the steps, by the cone in 81 % of them, and the return that set it was
        # more than 0.25 m beside the car's straight-ahead line in 91 % (median 0.99 m ahead, 0.34 m to
        # the side). Something closer than slow_path_near [m] to the laser: cone and sides as before (the
        # closest the car came to anything in that bag: 0.21 m). NOT driven on the car
        self.declare_parameter('slow_on_path', False)
        self.declare_parameter('slow_path_width', 0.30)
        self.declare_parameter('slow_path_near', 0.35)
        # shift the reference sideways when it runs through an obstacle (avoids getting stuck)
        self.declare_parameter('shift_ref', True)
        self.declare_parameter('bend_lookahead', 4.0)  # [m] of path the offsets are planned over
        self.declare_parameter('bend_extra', 0.03)     # [m] bent path keeps obs_radius + this clearance
        # detour complete v * bend_lead_time + bend_lead_dist [m] before the obstacle (0, 0 = original)
        self.declare_parameter('bend_lead_time', 0.0)  # [s]
        self.declare_parameter('bend_lead_dist', 0.0)  # [m]
        # keep the current detour where no offset is free (unseen space behind an obstacle)
        self.declare_parameter('bend_hold_blind', False)
        # added: detour planner that knows the car's turning limit (plan_lateral_offsets_curv); False = original
        self.declare_parameter('bend_curvature', False)
        self.declare_parameter('bend_curv_scale', 1.0)     # x tan(steering limit) / wheelbase per side
        self.declare_parameter('bend_station', 0.5)        # [m] between the planned offsets
        # added: stations further apart where the car's turning limit at its speed is gentler than the
        # grid can draw (plan_lateral_offsets_curv station_auto). False = as before. NOT driven on the car
        self.declare_parameter('bend_station_auto', False)
        self.declare_parameter('bend_consistency', 0.0)    # weight on |offset - last plan|: no side flipping
        # reference speed x slow_min_factor while the detour planner finds no free, drivable line
        self.declare_parameter('bend_fail_slow', False)
        # added: centre the obstacle grid this far ahead of the car [m] (see scan_to_grid)
        self.declare_parameter('grid_ahead', 0.0)
        self.declare_parameter('map_grid_ahead', 0.0)
        # added (experiment): [m] the grid cut to a strip this wide along the car (strip_grid), 0 = off
        # added: look further ahead only where the car is fast (the straights). The detour planner's path is
        # v * bend_look_time [s] long, between bend_lookahead and bend_lookahead_fast [m] (0 = off: always
        # bend_lookahead), and the grid is moved ahead with it so that it ends where the path ends; the
        # number of cells stays. 1.35 s: at 6 m/s the car needs ~8 m to slow down for something standing
        # (0.3 s of delays + braking at 2.5 m/s^2 to 2 m/s), at 4 m/s 3.6 m.
        # Simulator, v_max 6, a car parked on the main straight of final_track: with 6 m the detour is
        # planned 5.6 m before it and half the passes are closer than 0.4 m (race3_data/sim/plan_report.py)
        # added: the tyres in the detour plan. bend_ay [m/s^2] (0 = off): no curve of the plan sharper than
        # bend_ay / v^2, and where the plan is sharper than the waypoints the reference speed is held to what
        # that curve allows, braking for it with bend_decel [m/s^2] (plan_lateral_offsets_curv: ay, info)
        self.declare_parameter('bend_ay', 0.0)
        self.declare_parameter('bend_decel', 2.5)
        # added: the speed limit of a detour curve is never below this [m/s] (0 = no floor). The limit is
        # sqrt(bend_ay / curvature of the plan), and a plan that is NOT free bends as no car can: 1.5 m/s is
        # a curvature of 1.64 1/m, the car steers ~1.0. Bag run_1206_123019: the limit was below 2.5 m/s for
        # 90 s of 387 s of driving, below 2.0 for 52 s, 75 % of that from plans that were not free; with the
        # caps acting on the speed command (brake_direct) the car was braked to them at once.
        self.declare_parameter('bend_v_min', 0.0)
        # added (with bend_ay): True = a detour's curves as gentle as the car needs them at the waypoints'
        # speed there, where such a detour exists, not as sharp as the speed it has now allows
        # (plan_lateral_offsets_curv v_gentle). NOT driven on the car
        self.declare_parameter('bend_gentle', False)
        self.bend_vlim = None    # (distances [m], speeds [m/s]) of the last detour plan
        self.declare_parameter('bend_lookahead_fast', 0.0)
        self.declare_parameter('bend_look_time', 1.35)
        self.declare_parameter('grid_width', 0.0)
        # added (experiment): csv path, one line per control step with the detour plan and what the grid
        # and the plan cost in time ('' = off). race3_data/sim/plan_report.py reads it
        self.declare_parameter('bend_log', '')
        self.bend_log = None
        if self.get_parameter('bend_log').value:
            self.bend_log = open(self.get_parameter('bend_log').value, 'w', buffering=1)
            self.bend_log.write('t,x,y,yaw,v,grid_ms,bend_ms,ok,narrow_d,d_start,o_max,' + ','.join(f'o{k}' for k in range(1, 9)) + ',v_bend'
                                # added: what held the reference speed in this step: the scan factor, the factor
                                # after the detour / narrow-gap rules, the speed cap (follow, detour curves, hold)
                                ',f_obs,f_slow,v_cap\n')
        # added: brake for a narrow gap on the planned path ahead (narrow_gap_ahead): reference speed
        # <= sqrt(narrow_speed^2 + 2 narrow_decel (d - v latency)) with d the distance to the first point
        # of the bent path with < narrow_clearance [m] clearance. 0 = off
        self.declare_parameter('narrow_clearance', 0.0)
        self.declare_parameter('narrow_speed', 1.5)   # [m/s] at the narrow point
        self.declare_parameter('narrow_decel', 2.0)   # [m/s^2]
        self.narrow_d = None     # distance to the narrow point found by the last detour plan
        # added: static map + obstacle memory instead of "unseen = blocked" (MapObstacles)
        self.declare_parameter('use_map_prior', False)
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('obstacle_depth', 0.3)      # [m] assumed depth behind each obstacle return
        self.declare_parameter('obstacle_decay', 0.8)      # memory hits x this per scan
        self.declare_parameter('obstacle_range', 3.0)      # [m] only returns closer than this are remembered
        # added: [m] a return this close to a wall of the map is that wall (it blocks its own cell: no depth
        # behind it, not remembered). Was fixed at 0.15. The track's hoses move 0.3-0.4 m between the map and
        # the day (2026-12-05: up to 0.7 m), and each such stretch was a row of boxes 0.3 m deep on the track
        self.declare_parameter('obstacle_wall_margin', 0.15)
        self.bend_ok = True
        self.prev_bend = None    # (index of the first path point, offsets) of the last detour plan
        self.map_obs = None
        self.scan_seq = 0        # counts scans, so one scan is added to the memory only once
        self.mem_seq = -1
        # stuck recovery: back up when standing still for stuck_time s
        # cold start (after a reset) runs this many MPPI iterations at most. Each iteration costs
        # a full control step, so on a slow computer 10 iterations = a long blind gap, and a gap
        # longer than H*DT triggers the next reset -> keep it small on the car
        self.declare_parameter('cold_iters', int(MPPIConfig.N_ITER_COLD))
        self.declare_parameter('warm_iters', int(MPPIConfig.N_ITER))   # MPPI updates per control step
        self.t_grid = 0.0
        self.t_bend = 0.0
        self.declare_parameter('recovery', False)   # experimental: unreliable in tests, off
        self.declare_parameter('stuck_time', 1.0)       # [s]
        self.declare_parameter('reverse_time', 0.8)     # [s] shortest; up to 2.5 x when the nose is far off
        self.declare_parameter('reverse_speed', -0.6)   # [m/s]
        self.stuck_since = None
        self.stuck_at = None    # where the car was when it last moved on
        self.recover_until = None
        self.recover_steer = 0.0
        self.avoid = bool(self.get_parameter('avoid_obstacles').value)
        self.lidar_offset = float(self.get_parameter('lidar_offset').value)
        self.scan = None  # (ranges, angles, range_min) of the newest scan
        if self.avoid:
            self.scan_sub = self.create_subscription(
                LaserScan, self.get_parameter('scan_topic').value, self.scan_callback, qos)
            # the scan already sees the walls; the off-track penalty would only fight the detours
            self.config = dataclasses.replace(
                self.config, OFFTRACK_PENALTY=0.0,
                U_STD=(self.config.U_STD[0], float(self.get_parameter('steer_std').value)),
                OBS_RADIUS=float(self.get_parameter('obs_radius').value),
                OBS_MARGIN=float(self.get_parameter('obs_margin').value))
            cfg = self.config
            self.Sigma = _prior_sigma(cfg)
            # before the first scan: an all-free grid (zero obstacle cost), so the control loop
            # always runs the obstacle version of the step and only that one is compiled
            self.empty_grid = scan_to_grid(np.array([]), np.array([]), 0.0, 0.0, 0.0, 0.0, 0.0, cfg)
            self.get_logger().info(f'obstacle avoidance ON: {self.get_parameter("scan_topic").value}, '
                                   f'lidar_offset {self.lidar_offset} m, steer_std {cfg.U_STD[1]}, '
                                   f'obs_radius {cfg.OBS_RADIUS}, obs_margin {cfg.OBS_MARGIN}')
            if self.get_parameter('use_map_prior').value:
                # map_server publishes /map once, latched
                map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                     reliability=ReliabilityPolicy.RELIABLE)
                self.map_sub = self.create_subscription(
                    OccupancyGrid, self.get_parameter('map_topic').value, self.map_callback, map_qos)

        # ---- added: head-to-head. Other cars from the LiDAR (scripts/h2h.py): follow them, pass them ----
        self.declare_parameter('h2h', False)             # False = everything below is off
        self.declare_parameter('h2h_pass', True)         # False: follow only, never leave the line to pass
        self.declare_parameter('h2h_map_topic', '/map')  # static map: tells walls from cars
        self.declare_parameter('h2h_wall_margin', 0.25)  # [m] returns this close to a map wall are wall
        self.declare_parameter('h2h_range', 6.0)         # [m] cars are tracked up to this range
        # [m] an object is a moving car only after it has come this far forward along the track since it
        # was first seen (0 = by its speed alone). Bags race3_0002-0005: things that stand next to the
        # track and are not on the map counted as moving cars in 11-25 % of the scans while driving
        self.declare_parameter('h2h_moving_travel', 0.0)
        self.declare_parameter('h2h_opp_radius', float(MPPIConfig.OPP_RADIUS))
        self.declare_parameter('h2h_opp_margin', float(MPPIConfig.OPP_MARGIN))
        # the ego's body center ahead of its pose point [m]: sim pose = rear axle, car pose = laser
        self.declare_parameter('h2h_center_offset', 0.165 if self.use_sim else -0.105)
        self.declare_parameter('h2h_lat_sep', 0.7)       # [m] center-to-center sideways distance when passing
        self.declare_parameter('h2h_pass_kappa', 0.4)    # [1/m] pass only where the raceline is straighter
        self.declare_parameter('h2h_min_dv', 0.4)        # [m/s] pass only when this much faster
        # following distance, bumper to bumper: follow_gap + follow_time * v  [m, s]
        # 0.3 + 0.2 v (1.1 m at 4 m/s): close enough to attack out of a corner. Was 0.5 + 0.4 v
        # (2.1 m), which is what the 0.3 s of delay on the real car needs: raise it again there
        self.declare_parameter('h2h_follow_gap', 0.3)
        self.declare_parameter('h2h_follow_time', 0.2)
        # SWITCHBACK before the turn-in: a second body this far [m] on the inside of the defender
        self.declare_parameter('h2h_sb_block', 0.45)
        # how early the ego brakes behind a car: the deceleration it counts on [m/s^2] and its
        # reaction time [s] (pose age + control step + actuation). The defaults are for the car's
        # 0.3 s of delay; without delay they keep the ego 3 m behind a car of its own speed.
        # (1.0 is under half of what the car brakes with, and through a corner behind a car that
        # is slow there this term holds the ego 1.9-2.1 m back, where the same car without delays
        # is at 1.3-1.5 m. Tried with delays, 2026-11-29: 2.0 gives 1.6 m and no contact in 86
        # laps of the race map and 64 passes in Levine, and no pass on the race map that 1.0 does
        # not give. But behind a car as fast as itself the ego then reaches the next switchback
        # corner 1 m closer and 1 m/s faster, and in 6 of 8 runs was 0.06-0.23 m off that car's
        # rear corner at the apex. Left at 1.0.)
        self.declare_parameter('h2h_follow_decel', 1.0)
        self.declare_parameter('h2h_look_far', 0.0)      # [m] see h2h.Tactician (0 = its `look`, 4 m)
        self.declare_parameter('h2h_dv_same_place', False)   # see h2h.Tactician
        self.declare_parameter('h2h_keep_inside', False)     # see h2h.Tactician
        self.declare_parameter('h2h_gap_law', True)          # see h2h.Tactician (False: no following gap)
        self.declare_parameter('h2h_pass_blend', 1.0)        # see h2h.Tactician
        self.declare_parameter('h2h_pass_profile_fix', False)   # see where the passing line gets its speeds
        self.declare_parameter('h2h_follow_no_bend_cap', False)  # see where bend_vlim caps the speed
        self.declare_parameter('h2h_drop_max', 1.5)          # [m/s] see h2h.Tactician
        self.declare_parameter('h2h_pace_now', False)        # see h2h.Tactician
        self.declare_parameter('h2h_clear_side', 0.0)        # [m] see h2h.Tactician (0 = off)
        self.declare_parameter('h2h_soft_margin', 0.0)       # [m/s] see h2h.Tactician (0 = always)
        # a pass starts only if the ego can be h2h_finish_gap m past the car (centre to centre; -0.3 = its
        # nose 0.3 m in front, +0.25 = alongside) within h2h_finish_slack x the time the open stretch lasts.
        # Tactician alone, final_track, a car at 0.8 x the raceline's speed: with +0.25 a pass starts on the
        # main straight, on the right, and the ego is level with that car at s 19.6 -- the entry of the left
        # corner, on its OUTSIDE. Not the default.
        self.declare_parameter('h2h_finish_gap', -0.3)
        self.declare_parameter('h2h_finish_slack', 0.85)
        self.declare_parameter('h2h_brake_decel', 0.0)   # [m/s^2] see h2h.Tactician (0 = the first law)
        # added: a speed cap (following a car, a standing thing ahead, a curve of the detour) acts on the speed
        # COMMAND. The command is v + a0 * brake_lead_time with a0 MPPI's first acceleration, and that changes
        # by ~1 m/s^2 per step: with the cap at 3.2-4.0 m/s and the car at 6.9 the command was still +1.0, +0.6
        # for 0.4 s and -1.4 after 0.7 s (run_1205_210609 T 294.5: rear-ended the car ahead; run_1205_200613
        # T 277: the same before a standing box). Above the cap by more than brake_direct_margin, a0 is at
        # most -(v - cap - margin) / brake_direct_tau, not below MIN_ACCEL. Not for the factors of the scan
        # (obstacles next to the car, narrow gaps): those flicker, and the car should not brake hard for them.
        # added: setting off from a standstill. The command is v + a0 * accel_lead_time, and a0 climbs by
        # ~1 m/s^2 per step: after the deadman is pressed the commands are 0.13, 0.17, 0.46, 0.82 m/s, the
        # motor does not turn below ~0.5, and the car moves after 0.42 s (10 starts, run_1206_131441 / 142948).
        # Below launch_speed, with the reference at least 1.5 m/s above the car and no cap below that: a0 is
        # MAX_ACCEL at once and the command at least launch_speed. 0 = off.
        self.declare_parameter('launch_speed', 0.0)
        # added: the garbage collector's full pass looks at every object the process has, the JAX and ROS
        # ones from the start included: 120-260 ms every ~43 s on the car, a control step of 250-370 ms each
        # time, and it finds 0-10 objects (run_1206_124450, 131441, 142948: all but a few of the steps over
        # 200 ms). gc.freeze() after the warm-up, and once more the first time the car stands after 30 steps
        # (map received, every path compiled), takes what exists then out of those passes.
        self.declare_parameter('gc_freeze', False)
        self.declare_parameter('brake_direct', False)
        # brake_direct_ref: the same against the reference speed of the raceline itself. run_1206_160248
        # (v_max 9), T 639.7: 9.0 m/s at s 9.9 where the reference is 7.9, a0 between -0.7 and +1.1 for the
        # next 4 m, 2.5 m/s over at s 13.9, full braking only from s 14.6 (a detour cap), 3.4 m wide after it.
        self.declare_parameter('brake_direct_ref', False)
        self.declare_parameter('brake_direct_margin', 0.3)
        self.declare_parameter('brake_direct_tau', 0.4)
        self.declare_parameter('h2h_pass_margin', 0.5)   # [m] soft margin to the car being passed
        # > 0: corners are judged by the speed driven there (side by side behind slow cars, moving
        # up on the inside into a corner), e.g. 0.7 = 70 % of the grip. Off: it crashed in tests
        self.declare_parameter('h2h_grip_use', 0.0)
        self.declare_parameter('h2h_pass_wait', 3.0)     # [m] a pass may start this far before its room opens
        # [s] stand still this long after the map is there. For the simulator, where the
        # opponent's controller starts 1-3 s after the ego's: the ego then reached a car that was
        # only just moving off at 4 m/s. 0 on the car.
        self.declare_parameter('h2h_start_hold', 0.0)
        self.h2h_go_t = None
        self.declare_parameter('h2h_standing_cars', True)  # tracked objects that stand still count as car bodies
        self.declare_parameter('h2h_scan_motion', True)    # bring the scan from its own time to the pose's
        # added: turn every scan about the laser until its wall returns lie on the map's walls (MapObstacles.scan_yaw)
        self.declare_parameter('scan_yaw_fix', False)
        # added: a tracked thing that moves SIDEWAYS (h2h.OpponentTracker, `crossing`): the cells it will be in
        # when the ego gets there are blocked too, so the detour passes behind it. What the scan sees of it
        # now stays blocked as it is.
        self.declare_parameter('h2h_cross', False)
        self.declare_parameter('h2h_cross_speed', 0.5)     # [m/s] sideways, smoothed over 0.2 s
        self.declare_parameter('h2h_cross_travel', 0.25)   # [m] sideways since it was first seen
        self.declare_parameter('h2h_standing_speed', 1.8)  # [m/s] past a car that stands on the track
        # added: a standing object closer than this [m] to a wall of the map is not a car that stands on the
        # track: no car body in the cost and no h2h_standing_speed for it (the obstacle grid still has it).
        # 0 = off. Bag run_1202_143040, raceline v6: where the real boundary is 0.2-0.3 m inside the map's
        # wall (corner at s 42-46) the tracker has a standing object, and the reference went down to 1.8 m/s
        # there every lap with the detour plan free and no scan factor; 77 % of the steps with a speed cap
        # in that bag had no curve limit from the detour plan at all. NOT driven on the car
        self.declare_parameter('h2h_standing_wall', 0.0)
        # added: the inside line of a tight corner when the car ahead takes it wide (h2h.py Tactician._dive).
        # h2h_dive_out [m]: that car is this far outside of the raceline (0 = off); h2h_dive_kappa [1/m]:
        # a corner this tight; h2h_dive_gap [m]: from at most this far behind it; h2h_dive_dv [m/s]: closing
        # speed while still behind it. NOT driven on the car
        self.declare_parameter('h2h_dive_out', 0.0)
        self.declare_parameter('h2h_dive_kappa', 0.6)
        self.declare_parameter('h2h_dive_gap', 2.5)
        self.declare_parameter('h2h_dive_dv', 1.0)
        self.declare_parameter('h2h_react_time', 0.35)
        # the laser sees a car's rear box (12 x 12 x 20 cm, required on every car): True = a cluster
        # is that box, the car's center 0.23 m ahead of it; False = a cluster is the car's body
        self.declare_parameter('h2h_box', True)
        # the pose's stamp minus this is the time the pose is really from [s]: 0 with the fused pose,
        # ~0.125 with the particle filter's own pose (it stamps at publish time)
        self.declare_parameter('h2h_pose_lag', 0.0)
        # switchback: json of scripts/make_apex_lines.py in waypoints/ ('' = off). When the car ahead
        # covers the inside before a corner, the ego takes the late-apex line through it
        self.declare_parameter('h2h_lines', '')
        self.declare_parameter('h2h_sb_inside', 0.2)    # [m] the opponent counts as inside from here
        self.declare_parameter('h2h_sb_max_gap', 3.0)   # [m] only when this close behind it
        self.declare_parameter('h2h_sb_speed', 0.8)     # entry speed needed, as a fraction of the raceline's
        self.declare_parameter('h2h_sb_corners', '')    # 'corner2' or 'corner1,corner2': only these ('' = all)
        self.declare_parameter('h2h_sb_commit', False)  # True: a started switchback is never given up
        # True: the late-apex line at its own speeds, no dropping back before the corner to be behind the
        # defender where the lines cross (h2h.Tactician sb_full_speed)
        self.declare_parameter('h2h_sb_full_speed', False)
        # True: the defender's pace in a switchback is not taken while it gains speed, is 1.8 at the most, and a
        # defender past the point the ego is timed for has been past it for a while (h2h.Tactician sb_slow_fix)
        self.declare_parameter('h2h_sb_slow_fix', False)
        # what the timing aims for behind the defender (h2h.Tactician sb_margin, sb_cross_time): nose to tail
        # [m] where the lines are a car's width apart, and the closing time [s] added where they cross
        # (-1 = h2h_react_time + 0.1)
        self.declare_parameter('h2h_sb_margin', 0.15)
        self.declare_parameter('h2h_sb_cross_time', -1.0)
        # True: in a switchback the late-apex line is driven as it was made (h2h.Tactician sb_fixed_line)
        self.declare_parameter('h2h_sb_fixed_line', False)
        # True: in a switchback the scan's detour does not move the reference (shift_ref is skipped in that
        # state only). The obstacle cost of the plan itself stays: what the scan sees is still not driven
        # into. Simulator, 2026-12-09: with the defender crossing 1.4 m ahead the detour moved the line
        # 0.2-0.4 m out for the meter after the apex, in every pass.
        self.declare_parameter('h2h_sb_no_bend', False)
        # True: in a switchback the ego stays behind the defender's tail until it is a car's width on the
        # inside of that car (h2h.Tactician sb_wait)
        self.declare_parameter('h2h_sb_wait', False)
        self.declare_parameter('h2h_sb_wait_gap', 0.1)    # [m] nose to tail while it waits
        self.declare_parameter('h2h_sb_wait_sep', -1.0)   # [m] inside of the defender from where it goes (-1 = beside_sep)
        # [m] a corner is armed only if the line model predicts that the late-apex line gains at
        # least this much on a car that covers the inside there ('gain_m' of make_apex_lines.py).
        # Where the inside line costs the defender little (a hairpin around a thin island) or
        # there is no room to cut back (a narrow corner), going wide only loses ground.
        self.declare_parameter('h2h_sb_min_gain', 1.0)
        # the line model at run time: time the switchback by who is first where the lines cross,
        # and predict a car that covers the inside along the defender's line
        self.declare_parameter('h2h_sb_model', True)
        # right of way: next to a car, on the inside of the corner ahead and faster (or already ahead)
        # -> keep the line and the speed instead of following / braking when it closes the door
        self.declare_parameter('h2h_claim', True)
        self.declare_parameter('h2h_claim_dv', 0.2)     # [m/s] faster by at least this
        self.declare_parameter('h2h_claim_room', 0.15)  # [m] room the other car is expected to leave
        self.declare_parameter('h2h_log', '')            # csv path: one line per control step (debugging)
        # slow_near_obstacles looks at every scan return, walls included: in a hairpin the outer wall
        # is in the front cone and the car brakes for it (0.6 s of an 8.3 s lap in the simulator).
        # True: returns that are walls of the static map are left out, only real obstacles slow it
        self.declare_parameter('slow_ignore_walls', False)
        self.h2h = None
        self.h2h_log = None
        self.h2h_frame = None
        if self.avoid and (self.get_parameter('h2h').value or self.get_parameter('slow_ignore_walls').value):
            # the raceline as a frame + the static map (wall distances): for both features
            self.h2h_frame = h2h_lib.TrackFrame(self.waypoints)
            map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.h2h_map_sub = self.create_subscription(
                OccupancyGrid, self.get_parameter('h2h_map_topic').value, self.h2h_map_callback, map_qos)
        self.scan_stamp = 0.0             # stamp of the newest scan
        self.pose_buf = deque(maxlen=100) # (time, x, y, yaw): to look up the pose at the time of a scan
        if self.avoid and self.get_parameter('h2h').value:
            gp = lambda k: self.get_parameter(k).value
            self.config = dataclasses.replace(self.config, OPP_RADIUS=float(gp('h2h_opp_radius')),
                                              OPP_MARGIN=float(gp('h2h_opp_margin')),
                                              EGO_CENTER=float(gp('h2h_center_offset')))
            cfg = self.config
            box = bool(gp('h2h_box'))
            self.h2h_tracker = h2h_lib.OpponentTracker(self.h2h_frame, wall_margin=float(gp('h2h_wall_margin')),
                                                       max_range=float(gp('h2h_range')),
                                                       depth=0.05 if box else 0.2, center_ahead=0.23 if box else 0.0,
                                                       moving_travel=float(gp('h2h_moving_travel')),
                                                       cross_speed=float(gp('h2h_cross_speed')) if gp('h2h_cross') else 0.0,
                                                       cross_travel=float(gp('h2h_cross_travel')))
            self.h2h_extra, self.scan_yaw_stat = None, [0, 0.0, 0.0]   # scans, sum of eps^2, largest |eps|
            self.h2h_merge = False   # coming back to the raceline after a pass / switchback
            # (per waypoint: a_lat_zones hold for the line the ego passes on and for its late-apex line too)
            self.h2h_limits = dict(a_lat=self.a_lat_wp, a_lon=opts['a_lon'], v_min=self.v_min_wp, v_max=opts['v_max'])
            self.h2h_speed_scale = float(self.get_parameter('speed_scale').value)
            sb_corners, self.h2h_attack_wps = [], None
            self.h2h_sb_model = None
            if gp('h2h_lines'):
                ls = lines_lib.load_line_set(os.path.join(wp_dir, gp('h2h_lines')))
                d_att = lines_lib.fit_offsets(ls['attack'], len(self.waypoints))
                self.h2h_attack_d = d_att
                self.h2h_attack_wps = lines_lib.make_waypoints(
                    self.waypoints[:, :2], d_att, a_lat=self.a_lat_wp, a_lon=opts['a_lon'],
                    v_min=self.v_min_wp, v_max=opts['v_max'])
                self.h2h_attack_wps[:, 3] = np.clip(
                    self.h2h_attack_wps[:, 3] * float(self.get_parameter('speed_scale').value), 0.0, cfg.MAX_SPEED)
                # the same lines as the line model drives them, for the timing of the switchback
                # and for predicting a car that covers the inside (Tactician._sb_timing, sb_predict)
                d_def = lines_lib.fit_offsets(ls['defend'], len(self.waypoints))
                def_wps = lines_lib.make_waypoints(self.waypoints[:, :2], d_def, a_lat=opts['a_lat'], a_lon=opts['a_lon'],
                                                   v_min=opts['v_min'], v_max=opts['v_max'])

                def lap_clock(w):
                    seg = np.hypot(*(np.roll(w[:, :2], -1, axis=0) - w[:, :2]).T)
                    dt = seg / np.maximum(0.5 * (w[:, 3] + np.roll(w[:, 3], -1)), 1e-3)
                    return np.r_[0.0, np.cumsum(dt)[:-1]], float(dt.sum())
                (t_att, T_att), (t_def, T_def) = lap_clock(self.h2h_attack_wps), lap_clock(def_wps)
                def def_profile(slow, _w=def_wps.copy()):
                    # the defender's line for a car that takes corners `slow` times slower
                    _w[:, 3] = lines_lib.speed_profile(_w[:, :2], a_lat=opts['a_lat'] / slow ** 2, a_lon=opts['a_lon'],
                                                       v_min=opts['v_min'] / slow, v_max=opts['v_max'])
                    t, T = lap_clock(_w)
                    return _w[:, 3].copy(), (np.roll(t, -1) - t) % T
                self.h2h_sb_model = dict(d_att=d_att, d_def=d_def, v_att=self.h2h_attack_wps[:, 3].copy(),
                                         v_def=def_wps[:, 3], t_att=t_att, t_def=t_def, T_att=T_att, T_def=T_def,
                                         profile=def_profile)
                # (all of them now, 5 % apart: 0.2 s here instead of 10 ms each in the middle of a corner)
                self.h2h_sb_model['profiles'] = {g: def_profile(g / 20.0) for g in range(20, 37)}
                only = [c for c in str(gp('h2h_sb_corners')).split(',') if c]
                sb_corners = [c for c in ls['corners'] if not only or c['name'] in only]
                weak = [c for c in sb_corners if c.get('gain_m', np.inf) < float(gp('h2h_sb_min_gain'))]
                sb_corners = [c for c in sb_corners if c not in weak]
                self.get_logger().info(
                    f'switchback: {gp("h2h_lines")}, {len(sb_corners)} corners armed '
                    f'({", ".join("%s apex %.1f m" % (c["name"], c["s_apex"]) for c in sb_corners)}), '
                    f'late-apex line up to {np.abs(d_att).max():.2f} m from the raceline'
                    + (f'; not armed, predicted gain under {float(gp("h2h_sb_min_gain")):.1f} m: '
                       + ', '.join('%s (%+.1f m)' % (c['name'], c['gain_m']) for c in weak) if weak else ''))
            self.h2h_tac = h2h_lib.Tactician(self.h2h_frame, lat_sep=float(gp('h2h_lat_sep')),
                                             corners=sb_corners, sb_inside=float(gp('h2h_sb_inside')),
                                             sb_max_gap=float(gp('h2h_sb_max_gap')), sb_speed=float(gp('h2h_sb_speed')),
                                             sb_commit=bool(gp('h2h_sb_commit')),
                                             sb_full_speed=bool(gp('h2h_sb_full_speed')),
                                             sb_slow_fix=bool(gp('h2h_sb_slow_fix')),
                                             sb_margin=float(gp('h2h_sb_margin')),
                                             sb_fixed_line=bool(gp('h2h_sb_fixed_line')),
                                             sb_wait=bool(gp('h2h_sb_wait')), sb_wait_gap=float(gp('h2h_sb_wait_gap')),
                                             sb_wait_sep=float(gp('h2h_sb_wait_sep')),
                                             sb_cross_time=float(gp('h2h_sb_cross_time')),
                                             claim=bool(gp('h2h_claim')), claim_dv=float(gp('h2h_claim_dv')),
                                             pass_kappa=float(gp('h2h_pass_kappa')),
                                             min_dv=float(gp('h2h_min_dv')) if gp('h2h_pass') else 1e9,
                                             follow_gap=float(gp('h2h_follow_gap')),
                                             follow_time=float(gp('h2h_follow_time')),
                                             follow_decel=float(gp('h2h_follow_decel')), a_lat=float(opts['a_lat']),
                                             grip_use=float(gp('h2h_grip_use')), pass_wait=float(gp('h2h_pass_wait')),
                                             react_time=float(gp('h2h_react_time')),
                                             look_far=float(gp('h2h_look_far')),
                                             brake_decel=float(gp('h2h_brake_decel')),
                                             dv_same_place=bool(gp('h2h_dv_same_place')),
                                             keep_inside=bool(gp('h2h_keep_inside')),
                                             gap_law=bool(gp('h2h_gap_law')),
                                             pass_blend=float(gp('h2h_pass_blend')),
                                             drop_max=float(gp('h2h_drop_max')),
                                             pace_now=bool(gp('h2h_pace_now')),
                                             clear_side=float(gp('h2h_clear_side')),
                                             soft_margin=float(gp('h2h_soft_margin')),
                                             finish_gap=float(gp('h2h_finish_gap')),
                                             finish_slack=float(gp('h2h_finish_slack')),
                                             dive_out=float(gp('h2h_dive_out')), dive_kappa=float(gp('h2h_dive_kappa')),
                                             dive_gap=float(gp('h2h_dive_gap')), dive_dv=float(gp('h2h_dive_dv')))
            self.h2h_tac.sb_model = self.h2h_sb_model if gp('h2h_sb_model') else None
            self.h2h_seq = -1       # scan the tracker was last updated with
            self.h2h_t = None       # its time
            self.h2h_pose_lag = float(gp('h2h_pose_lag'))
            self.h2h_far = h2h_lib.predict_opponents(self.h2h_frame, [], np.zeros(cfg.H + 1), cfg.OPP_MAX,
                                                             margin=cfg.OPP_MARGIN)
            self.h2h_pub_t = 0.0
            self.h2h_marker_pub = self.create_publisher(MarkerArray, '/h2h/markers', 1)
            self.h2h_track_pub = self.create_publisher(Odometry, '/h2h/opp_track', 1)  # nearest car
            self.h2h = True
            if gp('h2h_log'):
                self.h2h_log = open(gp('h2h_log'), 'w')
                self.h2h_log.write('t,state,side,s_e,d_e,v_e,gap,d_opp,v_opp,v_cap,d_pass,n_moving,a_cmd,steer_cmd,dt_trk,'
                                   'f_slow,v_ref0,v_refH,f_obs,narrow_d,sb_lead,sb_slow,corner_slow,sb_early,sb_te,sb_to,sb_sc,d_ref,'
                                   # added: age_ms = the pose's stamp -> the start of this step; step_ms = start of the
                                   # step -> command published, of the step before (as a_cmd, steer_cmd)
                                   'age_ms,step_ms\n')
            self.get_logger().info(f'head-to-head ON: waiting for {gp("h2h_map_topic")}; '
                                   f'pass {"on" if gp("h2h_pass") else "off"}, '
                                   f'opp radius {cfg.OPP_RADIUS} / margin {cfg.OPP_MARGIN} m')

        # ---- diagnostics (logging only): where do the ~200 ms on the car come from ----
        # per-segment callback times [s], printed as p50/max with the 2 s log line
        self.seg = {k: [] for k in ('pre', 'ref', 'prep', 'obs', 'mppi', 'pub', 'age')}

        # garbage collector pauses: every gen-2 collection, other generations only if > 5 ms
        self._gc_t0 = None

        def _gc_cb(phase, info):
            if phase == 'start':
                self._gc_t0 = time.perf_counter()
            elif self._gc_t0 is not None:
                dt = time.perf_counter() - self._gc_t0
                if info['generation'] == 2 or dt > 0.005:
                    self.get_logger().warn(
                        f'GC gen-{info["generation"]} took {1e3 * dt:.0f} ms '
                        f'(collected {info["collected"]})')

        gc.callbacks.append(_gc_cb)

        # the warm-up compiles, once, with the final config: exactly the steps the control loop runs
        cfg = self.config
        z_x, z_ref = np.zeros(cfg.NX), np.zeros((cfg.H + 1, cfg.NX))
        t_compile = time.perf_counter()
        if self.h2h:
            mppi_step_h2h(self.key, self.U, z_x, z_ref, self.empty_grid, self.h2h_far, cfg)
        elif self.avoid and cfg.ADAPTIVE_COV:
            mppi_step_cov_obs(self.key, self.U, self.Sigma, z_x, z_ref, self.empty_grid, cfg)
        elif self.avoid:
            mppi_step_obs(self.key, self.U, z_x, z_ref, self.empty_grid, cfg)
        elif cfg.ADAPTIVE_COV:
            mppi_step_cov(self.key, self.U, self.Sigma, z_x, z_ref, cfg)
        else:
            mppi_step(self.key, self.U, z_x, z_ref, cfg)
        shift_warm_start(self.U, self.Sigma, 1, cfg)
        self.get_logger().info(f'warm-up compile: {time.perf_counter() - t_compile:.1f} s')

        # turned on only after all warm-up compiles: from here on every "Compiling ..."
        # line is a compile while driving
        jax.config.update("jax_log_compiles", True)
        self._gc_frozen, self._gc_n = 0, 0
        if self.get_parameter('gc_freeze').value:
            gc.collect()
            gc.freeze()
            self._gc_frozen = 1
            self.get_logger().info(f'garbage collector: {gc.get_freeze_count()} objects frozen after the warm-up')

    def odom_callback(self, odom_msg):
        cfg = self.config
        self._gc_n += 1
        if self._gc_frozen == 1 and self._gc_n > 30 and abs(odom_msg.twist.twist.linear.x) < 0.05 \
                and (self.measured_speed is None or abs(self.measured_speed) < 0.05):
            gc.collect()        # (the car stands: this pause costs nothing)
            gc.freeze()
            self._gc_frozen = 2
            self.get_logger().info(f'garbage collector: {gc.get_freeze_count()} objects frozen (standing, step {self._gc_n})')
        # TODO: extract the state x0 = [p_x, p_y, yaw, v] from the ROS msg
        p = odom_msg.pose.pose.position
        q = odom_msg.pose.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))
        v = odom_msg.twist.twist.linear.x  # body frame: forward speed
        if not self.use_sim and self.measured_speed is not None:
            v = self.measured_speed  # real car: speed from the VESC
        x0 = np.array([p.x, p.y, yaw, v])
        t_start = time.perf_counter()
        # added (h2h_log age_ms): how old the pose's stamp is when this step starts
        self.pose_age = (self.get_clock().now().nanoseconds * 1e-9
                         - (odom_msg.header.stamp.sec + 1e-9 * odom_msg.header.stamp.nanosec))
        if self.last_cb is not None:
            self.max_gap = max(self.max_gap, t_start - self.last_cb)
        self.last_cb = t_start

        # latency compensation: the command computed now reaches the car only after this step's
        # compute time, so plan from where the car will be then (last command held meanwhile)
        lat = float(self.get_parameter('latency_comp').value)
        if lat < 0.0:
            lat = min(self.comp_time, 0.2)
        # added (latency_hold): then the last command, held for this long (see the parameter)
        hold_s = float(self.get_parameter('latency_hold').value)
        if hold_s < 0.0:
            hold_s = min(self.comp_time, 0.2)
        if self.last_t is None:  # first message / cold start: nothing to compensate yet
            lat = hold_s = 0.0
        if lat + hold_s > 1e-3:
            a_prev, d_prev = self.last_cmd
            n_sub = int(np.ceil((lat + hold_s) / 0.01))
            h = (lat + hold_s) / n_sub
            # added (latency_history): over the delay the car still gets the commands sent during the
            # last `lat` s, in order -- not the last one held. With lat ~0.3 s holding the last one
            # predicted heading errors of 30+ deg whenever the steering changed (closed-loop sim)
            hist = list(self.cmd_hist) if self.get_parameter('latency_history').value else []
            now = time.monotonic()

            def cmd_at(tau, last=(0.0, 0.0)):
                for t_cmd, a_c, d_c in hist:   # the newest command sent by tau
                    if t_cmd > tau:
                        break
                    last = (a_c, d_c)
                return last

            # added (steer_rate): the wheels do not jump to a commanded angle, they turn there at
            # steer_rate at most. Predicting with the commanded angles turned the car further
            # than it really turns during the delay: MPPI planned from a pose that was already
            # into the corner, steered less, and the real car turned in late and ran 0.4-0.6 m
            # wide at every corner (8.6 s per lap instead of 7.8 with the car's delays; and the
            # longer the compensation, the worse). So: follow the angle the wheels really have.
            rate = float(self.get_parameter('steer_rate').value) if hist else 0.0
            if rate > 0.0:
                if self.steer_act is None:
                    self.steer_act, self.steer_act_t = cmd_at(now - lat)[1], now
                tt = self.steer_act_t          # bring it up to now with what reached the car since
                while tt < now - 1e-6:
                    dt_s = min(0.01, now - tt)
                    d_c = cmd_at(tt - lat, (0.0, self.steer_act))[1]
                    self.steer_act += float(np.clip(d_c - self.steer_act, -rate * dt_s, rate * dt_s))
                    tt += dt_s
                self.steer_act_t = now
            d_act = self.steer_act
            for j in range(n_sub):
                if hist:
                    # the command active then (past `now`: the newest one, held for latency_hold)
                    a_prev, d_prev = cmd_at(now - lat + j * h)
                if rate > 0.0:
                    d_act += float(np.clip(d_prev - d_act, -rate * h, rate * h))
                    d_prev = d_act
                x0 = x0 + h * np.array([x0[3] * np.cos(x0[2]), x0[3] * np.sin(x0[2]),
                                        float(yaw_rate(x0[3], d_prev, cfg, np)), a_prev])
            x0[3] = float(np.clip(x0[3], cfg.MIN_SPEED, cfg.MAX_SPEED))
        v_plan = float(x0[3])   # the speed when the command of this step takes effect

        # TODO: Calculate the reference trajectory for the next H steps
        #       with the current vehicle state.
        #       ref_x, ref_y, ref_yaw, ref_v are columns of self.waypoints
        # added: the obstacle slowdown scales the speed profile BEFORE the reference is built, so
        # the reference points are spaced for the slower speed too. Scaling only ref[:, 3] afterwards
        # left the points spaced for full speed, and the position cost (Q x, y = 5) beat the speed
        # cost (Q v = 1): bags wobble_1102_1350 / 1431 drove ~1.9 m/s at any obstacle distance
        scan = self.scan if self.avoid else None
        f_slow = 1.0
        # added (head-to-head): track the other cars, take the moving ones out of the scan (the static
        # obstacle code below then does not brake or detour for them), follow or pass the one ahead
        opp_pred, wps_h2h, v_cap = None, None, np.inf
        if self.avoid and scan is None:
            # Avoidance is on and there is no scan yet: do not drive blind. (In the simulator the
            # first scan sometimes comes a second after the first pose: the car set off without
            # it and ran into the car parked in front of it.)
            v_cap = 0.0
        if self.h2h and scan is not None:
            t_pose = odom_msg.header.stamp.sec + 1e-9 * odom_msg.header.stamp.nanosec
            scan, opp_pred, v_cap, wps_h2h = self.h2h_step(scan, p.x, p.y, yaw, v, t_pose, lat + hold_s)
        if time.time() < self.start_time:
            v_cap = 0.0
        hold = self.hold_reason(p.x, p.y)   # added: deadman released / pose far from the raceline
        if hold != self.hold_why:
            self.get_logger().warn(f'holding at speed 0: {hold}' if hold else 'released: driving')
            self.hold_why = hold
        if hold:
            v_cap = 0.0
        if scan is not None and self.get_parameter('slow_near_obstacles').value:
            r_slow = scan[0]
            if self.h2h_frame is not None and self.h2h_frame.wall_dist is not None \
                    and self.get_parameter('slow_ignore_walls').value:
                # walls of the map are not obstacles: only what the map does not have slows the car
                a_w = yaw + scan[1]
                ok = np.isfinite(r_slow)
                r0 = np.where(ok, r_slow, 0.0)
                wall = self.h2h_frame.clearance(p.x + self.lidar_offset * np.cos(yaw) + r0 * np.cos(a_w),
                                                p.y + self.lidar_offset * np.sin(yaw) + r0 * np.sin(a_w)) \
                    <= float(self.get_parameter('h2h_wall_margin').value)
                r_slow = np.where(ok & wall, np.inf, r_slow)
            f_slow = obstacle_speed_factor(r_slow, scan[1], scan[2],
                                           f_min=float(self.get_parameter('slow_min_factor').value),
                                           front_half_angle=float(self.get_parameter('slow_front_angle').value),
                                           front_stop=float(self.get_parameter('slow_front_stop').value),
                                           front_free=float(self.get_parameter('slow_front_free').value),
                                           side_stop=float(self.get_parameter('slow_side_stop').value),
                                           side_free=float(self.get_parameter('slow_side_free').value))
            # added (slow_on_path): while the last detour plan is free and drivable, only what lies on that
            # plan slows the car, not what it passes. Not when something is closer than slow_path_near
            # to the laser: then the cone and the sides count as before
            path_xy = getattr(self, 'last_bent_path', None)
            if (f_slow < 1.0 and self.get_parameter('slow_on_path').value and self.bend_ok
                    and path_xy is not None and self.get_parameter('shift_ref').value):
                near = r_slow[np.isfinite(r_slow) & (r_slow > max(float(scan[2]), 0.1)) & (np.abs(scan[1]) < 0.5 * np.pi)]
                if not len(near) or float(np.min(near)) >= float(self.get_parameter('slow_path_near').value):
                    f_slow = max(f_slow, path_speed_factor(
                        r_slow, scan[1], p.x + self.lidar_offset * np.cos(yaw), p.y + self.lidar_offset * np.sin(yaw),
                        yaw, path_xy, float(self.get_parameter('slow_path_width').value),
                        f_min=float(self.get_parameter('slow_min_factor').value),
                        d_stop=float(self.get_parameter('slow_front_stop').value),
                        d_free=float(self.get_parameter('slow_front_free').value)))
        f_obs = f_slow   # for the h2h log: the part from returns near the car
        if scan is not None and not self.bend_ok and self.get_parameter('bend_fail_slow').value:
            # added: the last detour plan found no free, drivable line -> slow down early
            f_slow = min(f_slow, float(self.get_parameter('slow_min_factor').value))
        if scan is not None and self.narrow_d is not None:
            # added: narrow gap ahead on the last detour plan -> brake in time to reach it at narrow_speed
            lat_s = max(float(self.get_parameter('latency_comp').value), 0.0) + hold_s
            d = self.narrow_d - max(v, 0.0) * (lat_s + cfg.DT)   # the plan is one step old
            # (its own name: as `v_cap` this replaced the head-to-head follow cap whenever a narrow
            # gap was in sight, and the car accelerated at full throttle 1.4 m/s over the cap into
            # the hairpin behind a 0.7x car and hit it)
            v_narrow = np.sqrt(float(self.get_parameter('narrow_speed').value) ** 2
                               + 2.0 * float(self.get_parameter('narrow_decel').value) * max(d, 0.0))
            i_car = int(np.argmin(np.hypot(self.waypoints[:, 0] - p.x, self.waypoints[:, 1] - p.y)))
            # (head-to-head) ... unless the narrow point is BEHIND a moving car ahead: what the
            # scan cannot see past that car is not a gap between obstacles. (Levine, 40 passes
            # behind a car: 389 steps with a narrow gap, every one of them beyond that car, none
            # on the same stretches without a car ahead; each took 15-25 % off the reference
            # speeds for a step or two.) The car itself is the tactician's to follow or pass.
            gap_h2h = self.h2h_tac.gap if self.h2h else np.nan
            if not (np.isfinite(gap_h2h) and gap_h2h > 0.0 and self.narrow_d > gap_h2h - 0.5):
                f_slow = min(f_slow, v_narrow / max(float(self.waypoints[i_car, 3]), 0.1))
        # added (h2h_follow_no_bend_cap): not while a car within 6 m ahead is the tactician's target. Behind a car
        # the detour plan is "not free" and swings 0.7-1.0 m from side to side, its curve limit (2.5-3.4 m/s)
        # comes and goes from step to step, and with the caps acting on the speed command the ego brakes at
        # -1.5..-2 m/s^2 and lets go again: run_1206_190821, FOLLOW: the tactician's own cap below the ego's
        # speed in 6 % of the steps, this one below the tactician's in 39 %. The tactician's cap, the scan
        # factor and MPPI's own obstacle and car costs stay.
        gap_t = self.h2h_tac.gap if self.h2h else np.nan
        behind_car = bool(self.get_parameter('h2h_follow_no_bend_cap').value and np.isfinite(gap_t) and 0.0 < gap_t < 6.0)
        if scan is not None and self.bend_vlim is not None and not behind_car:
            # added (bend_ay): the curves of the last detour plan, each with the speed the tyres allow
            # there: be that slow when the car gets there
            d_b = self.bend_vlim[0] - max(v, 0.0) * (max(float(self.get_parameter('latency_comp').value), 0.0) + hold_s + cfg.DT)
            v_cap = min(v_cap, float(np.min(np.sqrt(
                self.bend_vlim[1] ** 2 + 2.0 * float(self.get_parameter('bend_decel').value) * np.maximum(d_b, 0.0)))))
        wps = self.waypoints if wps_h2h is None else wps_h2h  # PASS: the line next to the opponent
        t_a = time.perf_counter()
        # v_cap (following a car) is a speed, not a factor: a factor taken at the car's own waypoint
        # still lets the reference speed up further ahead, where the profile is faster
        ref = self.calc_ref_trajectory(x0, wps[:, 0], wps[:, 1], wps[:, 2],
                                       np.minimum(wps[:, 3] * f_slow, v_cap))
        self.v_cap_now = float(v_cap)     # for brake_direct
        self.h2h_dbg = (f_slow, float(np.asarray(ref)[1, 3]), float(np.asarray(ref)[-1, 3]), f_obs,
                        -1.0 if self.narrow_d is None else self.narrow_d)  # for the h2h log
        t_b = time.perf_counter()

        # TODO: warm start: the first input of self.U was applied at the last
        #       step, so shift self.U one step forward (drop the first input
        #       and repeat the last one)
        # Shift by the number of DT steps elapsed since the last shift (odom can arrive
        # faster than 1/DT); reset if time jumps backwards or the car is teleported.
        t = odom_msg.header.stamp.sec + 1e-9 * odom_msg.header.stamp.nanosec
        # same reset conditions as before, but log which one fired
        reasons = []
        if self.last_t is not None:
            d_jump = np.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
            # (changed: 1 m more than the car's speed explains, not 1 m. Between two poses 0.14 s apart a
            # car at 7 m/s drives 1 m: bag run_1205_195528, six 'jumps' of 1.03-1.17 m on the straight at
            # 4.7-7.5 m/s after steps of 84-220 ms, the plan thrown away each time. Over all runs of
            # 2026-12-02 and 12-05: 33 resets by the old rule, 5 by this one, those five 1.3-16 m at 0-1.6 m/s)
            dt_pose = float(np.clip(t - self.last_pose_t, 0.0, cfg.H * cfg.DT)) if self.last_pose_t is not None else 0.0
            if d_jump > 1.0 + max(float(v), self.last_v, 0.0) * dt_pose:
                reasons.append(f'pose jump {d_jump:.2f} m')
            if t < self.last_t:
                reasons.append(f'stamp backwards {1e3 * (t - self.last_t):.0f} ms')
            elif t - self.last_t > cfg.H * cfg.DT:
                reasons.append(f'gap {t - self.last_t:.2f} s')
        if self.last_t is None or reasons:
            if reasons:  # the cold start on the first message is expected: not reported
                self.get_logger().warn('cold reset: ' + ', '.join(reasons))
            self.U = jnp.zeros((cfg.H, cfg.NU))
            self.Sigma = _prior_sigma(cfg)
            self.last_t = t
            self.cold = True
        else:
            n = int((t - self.last_t) / cfg.DT + 1e-6)
            if n > 0:
                self.U, self.Sigma = shift_warm_start(self.U, self.Sigma, n, cfg)
                self.last_t += n * cfg.DT
        self.last_xy = (p.x, p.y)
        self.last_pose_t, self.last_v = t, float(v)
        t_c = time.perf_counter()

        # added: local clearance grid from the newest scan, placed with the measured pose
        # (not the latency-compensated x0: the scan was taken where the car is now)
        obs = self.empty_grid if self.avoid else None  # no scan yet: nothing seen, no obstacle cost
        if scan is not None:
            ranges, angles, range_min = scan
            tg = time.perf_counter()
            if self.map_obs is not None:  # added: map + obstacle memory (use_map_prior)
                if self.mem_seq != self.scan_seq:
                    self.map_obs.update(ranges, angles, range_min, p.x, p.y, yaw, self.lidar_offset)
                    self.mem_seq = self.scan_seq
                obs = self.map_obs.local_grid(
                    ranges, angles, range_min, p.x, p.y, yaw, self.lidar_offset, cfg,
                    ahead=self.grid_ahead_at(v, 'map_grid_ahead'),
                    extra=getattr(self, 'h2h_extra', None) if self.h2h else None,
                )
            else:
                obs = scan_to_grid(ranges, angles, range_min, p.x, p.y, yaw, self.lidar_offset, cfg,
                                   ahead=self.grid_ahead_at(v, 'grid_ahead'))
            if float(self.get_parameter('grid_width').value) > 0.0:
                obs = strip_grid(obs, p.x, p.y, yaw, float(self.get_parameter('grid_width').value), cfg)
            tb = time.perf_counter()
            # added (h2h_sb_no_bend): in a switchback the line is the line
            sb_line = bool(self.h2h and self.get_parameter('h2h_sb_no_bend').value
                           and self.h2h_tac.state == self.h2h_tac.SWITCHBACK)
            if sb_line:
                self.bend_ok, self.narrow_d, self.bend_vlim, self.prev_bend, self.last_bent_path = True, None, None, None, None
            if self.get_parameter('shift_ref').value and not sb_line:
                wps_saved, self.waypoints = self.waypoints, wps  # detours are planned around the line in use
                try:
                    ref = self.bend_ref(np.asarray(ref, dtype=float), p.x, p.y, yaw, obs,
                                        (ranges, angles), cfg, v=v)
                finally:
                    self.waypoints = wps_saved
            te = time.perf_counter()
            self.t_grid = 0.9 * self.t_grid + 0.1 * (tb - tg)   # timing for the log line
            self.t_bend = 0.9 * self.t_bend + 0.1 * (te - tb)
            if self.bend_log is not None and self.prev_bend is not None and self.get_parameter('shift_ref').value:
                o = np.asarray(self.prev_bend[1], dtype=float)     # offsets every 0.1 m of path, from the car
                far = np.nonzero(np.abs(o) > 0.1)[0]
                at = [f'{o[10 * k]:.2f}' if 10 * k < len(o) else 'nan' for k in range(1, 9)]
                self.bend_log.write(
                    f'{time.time():.3f},{p.x:.3f},{p.y:.3f},{yaw:.3f},{v:.2f},{1e3 * (tb - tg):.2f},{1e3 * (te - tb):.2f},'
                    f'{int(self.bend_ok)},{-1.0 if self.narrow_d is None else self.narrow_d:.2f},'
                    f'{0.1 * far[0] if len(far) else -1.0:.1f},{o[int(np.argmax(np.abs(o)))]:.2f},' + ','.join(at)
                    + (f',{float(np.min(self.bend_vlim[1])):.2f}' if self.bend_vlim is not None else ',inf')
                    + f',{f_obs:.2f},{f_slow:.2f},{min(float(v_cap), 99.0):.2f}\n')

        # a new random key at every step, so MPPI draws new samples
        subkey = self.next_key()
        t_o = time.perf_counter()
        # TODO: run MPPI, keep the new mean control sequence in self.U
        # From a cold start (U = 0) a single update is noisy, so iterate a few times
        was_cold = self.cold
        # warm_iters: MPPI updates per control step. One update per step is one improvement of
        # the plan per step: at the simulator's 166 steps per second the plan is refined 166 times
        # a second, at the car's 22 only 22 times, and the same controller is 0.65 s per lap
        # slower on the same track with no delay at all (it turns in late and runs wide).
        n_iter = cfg.N_ITER_COLD if self.cold else max(cfg.N_ITER, int(self.get_parameter('warm_iters').value))
        if self.cold:  # added: fewer cold-start iterations on a slow computer (car)
            n_iter = min(n_iter, int(self.get_parameter('cold_iters').value))
        self.cold = False
        for it in range(n_iter):
            if it > 0:
                subkey = self.next_key()
            if self.h2h:  # added: obstacle cost plus the moving-car cost
                self.U, X, w = mppi_step_h2h(subkey, self.U, x0, ref, obs,
                                             self.h2h_far if opp_pred is None else opp_pred, cfg)
            elif obs is not None:  # added: same update plus the obstacle cost
                if cfg.ADAPTIVE_COV:
                    self.U, X, w, self.Sigma = mppi_step_cov_obs(subkey, self.U, self.Sigma, x0, ref, obs, cfg)
                else:
                    self.U, X, w = mppi_step_obs(subkey, self.U, x0, ref, obs, cfg)
            elif cfg.ADAPTIVE_COV:
                self.U, X, w, self.Sigma = mppi_step_cov(subkey, self.U, self.Sigma, x0, ref, cfg)
            else:
                self.U, X, w = mppi_step(subkey, self.U, x0, ref, cfg)
        # wait for the GPU here (float(self.U[0, 0]) below waits anyway), so the
        # wait is counted in the mppi segment instead of pub
        self.U.block_until_ready()
        t_d = time.perf_counter()

        # TODO: publish drive message: steering delta_0, speed v + a_0 * DT
        #       (float() turns a JAX array into a number)
        # copy U to the CPU once: every self.U[i, j] is its own GPU op (~5 ms each on the car)
        U_host = np.asarray(self.U)
        a0 = float(np.clip(U_host[0, 0], cfg.MIN_ACCEL, cfg.MAX_ACCEL))
        delta0 = float(np.clip(U_host[0, 1], cfg.MIN_STEER, cfg.MAX_STEER))
        drive = AckermannDriveStamped()
        drive.header.stamp = self.get_clock().now().to_msg()
        drive.header.frame_id = 'ego_racecar/base_link' if self.use_sim else 'base_link'
        drive.drive.steering_angle = delta0
        lead = float(self.get_parameter('accel_lead_time' if a0 > 0.0 else 'brake_lead_time').value)
        # speed_cmd_predicted: v + a0 * lead from the speed the car WILL have when the command
        # arrives (the latency-compensated one the plan starts from), not the one measured now.
        # With 0.19 s of delay and the measured speed, a command sent while accelerating at
        # 2.5 m/s^2 is 0.5 m/s old on arrival: it asked for about the speed the car had by then,
        # and the car accelerated at half of what MPPI planned (1.3 instead of 2.4 m/s^2 in the
        # simulator: 0.4 s per lap on the two straights).
        v_cmd = v_plan if self.get_parameter('speed_cmd_predicted').value else v
        if self.get_parameter('brake_direct').value:
            v_lim_now = getattr(self, 'v_cap_now', np.inf)
            if self.get_parameter('brake_direct_ref').value and self.h2h_dbg is not None:
                v_lim_now = min(v_lim_now, float(self.h2h_dbg[1]))
            over = v_cmd - v_lim_now - float(self.get_parameter('brake_direct_margin').value)
            if over > 0.0:
                a0 = max(min(a0, -over / max(float(self.get_parameter('brake_direct_tau').value), 0.05)),
                         float(cfg.MIN_ACCEL))
                lead = float(self.get_parameter('brake_lead_time').value)
        launch = float(self.get_parameter('launch_speed').value)
        boost = 0.0
        if launch > 0.0 and 0.0 <= v < launch and self.h2h_dbg is not None \
                and min(self.h2h_dbg[1], getattr(self, 'v_cap_now', np.inf)) > max(v, 0.0) + 1.5:
            a0 = float(cfg.MAX_ACCEL)
            lead = float(self.get_parameter('accel_lead_time').value)
            boost = launch
        drive.drive.speed = float(np.clip(max(v_cmd + a0 * lead, boost), cfg.MIN_SPEED, cfg.MAX_SPEED))
        # added: stuck recovery. MPPI only drives forward, so in a spot where every forward
        # trajectory collides (stopped with the nose at a wall after a swerve, or behind an
        # obstacle in a tight turn) it brakes and stays there for good: twice in the head-to-head
        # tests, for the rest of the run. After stuck_time s standing still although the reference
        # wants to move, back up for reverse_time s, steering so that the nose turns back to the
        # direction of the track (backing up with the wheels to the left turns the nose to the
        # right). The first version steered "opposite to what MPPI wants", but a planner whose
        # every trajectory collides wants nothing in particular, and it backed up into the wall.
        if self.avoid and self.get_parameter('recovery').value:
            if self.recover_until is not None and t < self.recover_until:
                i_near = int(np.argmin(np.hypot(self.waypoints[:, 0] - p.x, self.waypoints[:, 1] - p.y)))
                err = float(np.arctan2(np.sin(yaw - self.waypoints[i_near, 2]), np.cos(yaw - self.waypoints[i_near, 2])))
                # what is behind the car (the laser does not see there): the map, where there is one
                frame = self.h2h_frame
                rear = np.inf if frame is None or frame.wall_dist is None else float(frame.clearance(
                    p.x - 0.35 * np.cos(yaw), p.y - 0.35 * np.sin(yaw)))
                if (self.recover_steer != 0.0 and abs(err) < 0.2) or rear < 0.2:
                    self.recover_until = t      # the nose points down the track again, or a wall is behind
                else:
                    drive.drive.speed = float(self.get_parameter('reverse_speed').value)
                    drive.drive.steering_angle = self.recover_steer
            else:
                if self.recover_until is not None:  # recovery just ended: plan from scratch
                    self.recover_until = None
                    self.U = jnp.zeros((cfg.H, cfg.NU))
                    self.cold = True
                # Stuck = the reference wants to move and the car has not come 0.15 m in stuck_time
                # s. (Not "the speed is zero": against a wall with the car's delays the speed
                # twitches as it pushes on, 21 contacts in 12 s, and the timer never ran out.)
                moved = self.stuck_at is None or np.hypot(p.x - self.stuck_at[0], p.y - self.stuck_at[1]) > 0.15
                if float(ref[0, 3]) > 0.3 and not moved:
                    if t - self.stuck_since > float(self.get_parameter('stuck_time').value):
                        i_near = int(np.argmin(np.hypot(self.waypoints[:, 0] - p.x, self.waypoints[:, 1] - p.y)))
                        err = float(np.arctan2(np.sin(yaw - self.waypoints[i_near, 2]),
                                               np.cos(yaw - self.waypoints[i_near, 2])))  # + = nose to the left
                        # nose off to the left: wheels left (backing up then turns it right), and
                        # the other way round; nearly straight: back up straight
                        # (straight below 0.25 rad: a steered reverse ends as soon as the nose is
                        # within 0.2 rad, so one started at 0.15 rad ended at once, again and again)
                        self.recover_steer = 0.0 if abs(err) < 0.25 else (cfg.MAX_STEER if err > 0.0 else cfg.MIN_STEER)
                        # the further off, the longer (0.6 m/s with full lock turns about 0.6 rad/s)
                        self.recover_until = t + float(np.clip(abs(err) / 0.6, 1.0, 2.5)) \
                            * float(self.get_parameter('reverse_time').value)
                        self.stuck_at = None
                        self.get_logger().warn(f'stuck (nose {np.degrees(err):+.0f} deg off the track direction) '
                                               f'-> backing up for {self.recover_until - t:.1f} s')
                else:
                    self.stuck_at, self.stuck_since = (p.x, p.y), t   # moved on, or standing on purpose
        if hold:   # added: whatever was planned (the reference speed is already 0: v_cap above)
            drive.drive.speed = 0.0
        self.drive_pub.publish(drive)
        self.last_done = time.perf_counter()   # for the pose watchdog
        self.last_cmd = (a0, delta0)
        self.cmd_hist.append((time.monotonic(), a0, delta0))
        t_e = time.perf_counter()
        self.step_time = t_e - t_start   # added (h2h_log step_ms): start of the step -> command published

        # odom stamp age at publish time (includes the particle filter's delay)
        age = self.get_clock().now().nanoseconds * 1e-9 - t
        if not was_cold:  # cold-start solves are logged on their own, not mixed into the stats
            for k, val in zip(self.seg, (t_a - t_start, t_b - t_a, t_c - t_b, t_o - t_c,
                                         t_d - t_o, t_e - t_d, age)):
                self.seg[k].append(val)
        else:
            self.get_logger().info(f'cold solve ({n_iter} iters): {1e3 * (t_d - t_o):.0f} ms')

        # timing (EMA) for latency compensation + a log line every 2 s
        dt_step = time.perf_counter() - t_start
        if not was_cold:  # cold starts run several iterations: not representative of the delay
            self.comp_time = dt_step if self.comp_time == 0.0 else 0.9 * self.comp_time + 0.1 * dt_step
        if t_start - self.last_log > 2.0:
            self.last_log = t_start
            ess = 1.0 / float(np.sum(np.asarray(w)[:, 0] ** 2))
            msg = (f'control step {1e3 * self.comp_time:.1f} ms, max gap {1e3 * self.max_gap:.0f} ms, '
                   f'v={v:.2f} m/s, ESS={ess:.0f}/{cfg.T}')
            if self.h2h:
                trk = self.h2h_tracker.confirmed()
                msg += (f', h2h {self.h2h_tac.state} {self.h2h_tac.info}, '
                        f'cars {sum(tr.moving for tr in trk)}/{len(trk)}')
                n_cross = sum(getattr(tr, 'crossing', False) for tr in self.h2h_tracker.tracks)
                if n_cross:
                    msg += f', {n_cross} crossing'
                st = self.scan_yaw_stat
                if st[0]:
                    msg += (f', scan yaw fix {np.degrees(np.sqrt(st[1] / st[0])):.1f} deg rms, '
                            f'max {np.degrees(st[2]):.1f}')
                    self.scan_yaw_stat = [0, 0.0, 0.0]
            if self.avoid:  # added: where the time goes
                msg += f', grid {1e3 * self.t_grid:.1f} ms, bend {1e3 * self.t_bend:.1f} ms'
            if self.max_gap > 0.1:  # the car drove blind for > 0.1 s: VM / visualization hiccup
                self.get_logger().warn(msg + '  <- hiccup')
            else:
                self.get_logger().info(msg)
            self.max_gap = 0.0
            stats = ' | '.join(f'{k} {1e3 * np.median(val):.1f}/{1e3 * np.max(val):.0f}'
                               for k, val in self.seg.items() if val)
            if stats:
                self.get_logger().info(f'p50/max ms: {stats}')
            for val in self.seg.values():
                val.clear()

        # TODO (optional, debugging only): visualize the reference, the trajectory
        #       of self.U and a few sampled trajectories, colored by their weight
        if self.get_parameter('visualize').value:
            self.publish_markers(odom_msg.header.frame_id or 'map', x0, ref, X, w)

    # ------------------------------------------------------------------ added
    def lookahead_at(self, v):
        """added: [m] of path the detour is planned over at speed v (bend_lookahead_fast)"""
        base = float(self.get_parameter('bend_lookahead').value)
        fast = float(self.get_parameter('bend_lookahead_fast').value)
        if fast <= base:
            return base
        return float(np.clip(max(v, 0.0) * float(self.get_parameter('bend_look_time').value), base, fast))

    def grid_ahead_at(self, v, name):
        """added: [m] the grid is centred ahead of the car: the parameter `name`, and further where the
        path is longer than the grid reaches (bend_lookahead_fast)"""
        ahead = float(self.get_parameter(name).value)
        if float(self.get_parameter('bend_lookahead_fast').value) > 0.0:
            ahead = max(ahead, self.lookahead_at(v) - 0.5 * self.config.OBS_CELLS * self.config.OBS_RES)
        return ahead

    def bend_ref(self, ref, px, py, yaw, obs, scan, cfg, v=0.0):
        """
        added: plan sideways offsets along the next bend_lookahead meters of the waypoints,
        starting from the car's own sideways position, and move each reference point by the
        offset at its distance along the path
        """
        gp = lambda k: self.get_parameter(k).value
        opts = dict(lookahead=self.lookahead_at(v), extra=float(gp('bend_extra')),
                    lead_time=float(gp('bend_lead_time')), lead_dist=float(gp('bend_lead_dist')),
                    hold_blind=bool(gp('bend_hold_blind')), curvature=bool(gp('bend_curvature')),
                    curv_scale=float(gp('bend_curv_scale')), station=float(gp('bend_station')),
                    consistency=float(gp('bend_consistency')), map_prior=self.map_obs is not None,
                    ay=float(gp('bend_ay')), gentle=bool(gp('bend_gentle')),
                    station_auto=bool(gp('bend_station_auto')), info={})
        path, o_path, i0, self.bend_ok = detour_offsets(self.waypoints, px, py, yaw, v, obs,
                                                        (scan[0], scan[1]), self.lidar_offset, cfg, opts,
                                                        self.prev_bend)
        self.prev_bend = (i0, o_path)
        self.bend_vlim = (opts['info']['d'], np.maximum(opts['info']['v_lim'], float(gp('bend_v_min')))) \
            if 'v_lim' in opts['info'] else None
        clearance = float(gp('narrow_clearance'))
        frame = self.h2h_frame
        map_clear = frame.clearance if (frame is not None and frame.wall_dist is not None
                                        and gp('slow_ignore_walls')) else None
        self.narrow_d = narrow_gap_ahead(path, o_path, obs, cfg, clearance, map_clear=map_clear)[0] \
            if clearance > 0.0 else None
        out = bend_reference(ref, path, o_path)
        self.last_bent_path = np.c_[path[:, 0] - o_path * np.sin(path[:, 2]),
                                    path[:, 1] + o_path * np.cos(path[:, 2])]
        return out

    def joy_callback(self, msg):
        """added (deadman): is the button held in the newest /joy message"""
        b = int(self.get_parameter('deadman_button').value)
        self.joy = (time.monotonic(), 0 <= b < len(msg.buttons) and msg.buttons[b] == 1)

    def hold_reason(self, px, py):
        """added: why the car must stand right now ('' = it may drive)"""
        if int(self.get_parameter('deadman_button').value) >= 0:
            if self.joy is None:
                return f'no {self.get_parameter("joy_topic").value} message yet (deadman)'
            if time.monotonic() - self.joy[0] > float(self.get_parameter('deadman_timeout').value):
                return f'{self.get_parameter("joy_topic").value} stopped (deadman)'
            if not self.joy[1]:
                return 'deadman button not held'
        far = float(self.get_parameter('max_line_dist').value)
        if far > 0.0:
            d = float(np.hypot(self.waypoints[:, 0] - px, self.waypoints[:, 1] - py).min())
            if d > far:
                return (f'the pose is {d:.1f} m from the raceline (limit {far:.1f} m): wrong map / raceline, '
                        f'or the localization has no start pose')
        return ''

    def watchdog(self):
        """added (pose_timeout): poses stopped coming while the node was driving -> speed 0"""
        if self.last_done is None:
            return
        # (since the last command went out, not since the last pose came in: after a slow step
        # this timer runs before the next pose that is already waiting)
        age = time.perf_counter() - self.last_done
        lost = age > float(self.get_parameter('pose_timeout').value)
        if lost:
            drive = AckermannDriveStamped()
            drive.header.stamp = self.get_clock().now().to_msg()
            drive.header.frame_id = 'ego_racecar/base_link' if self.use_sim else 'base_link'
            self.drive_pub.publish(drive)   # speed 0, wheels straight
        if lost != self.pose_lost:
            self.pose_lost = lost
            if lost:
                self.get_logger().error(f'no pose on {self.get_parameter("odom_topic").value} for {age:.2f} s: sending speed 0')
            else:
                self.get_logger().warn('poses are back')

    def restart_callback(self, msg):
        """added: the simulator has put the cars back on their start poses: stand until the given
        time (+ start_offset) and forget what was seen and decided before the jump"""
        self.start_time = float(msg.data) + float(self.get_parameter('start_offset').value)
        self.U = jnp.zeros((self.config.H, self.config.NU))
        self.cold = True
        if self.h2h:
            tac = self.h2h_tac
            self.h2h_tracker.tracks = []
            tac.state, tac.side, tac.target, tac.corner, tac.sb_exit = tac.FREE, 0, None, None, False
            self.h2h_merge = False
            self.pose_buf.clear()

    def h2h_map_callback(self, msg):
        """added (head-to-head): the static map -> wall distances and the free width beside the raceline"""
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        self.h2h_frame.set_map((data >= 50) | (data < 0), info.resolution,
                               info.origin.position.x, info.origin.position.y)
        f = self.h2h_frame
        self.get_logger().info(f'head-to-head map: {info.width} x {info.height} cells, track width '
                               f'{(f.w_left + f.w_right).min():.2f}-{(f.w_left + f.w_right).max():.2f} m, '
                               f'raceline |kappa| max {np.abs(f.kappa).max():.2f} 1/m')

    def h2h_step(self, scan, px, py, yaw, v, t_pose, lat):
        """
        added (head-to-head), once per control step.
        :return: the scan without the moving cars, their predicted poses for the MPPI cost
                 (OPP_MAX, H+1, 3), a speed cap [m/s] for following (inf = none), and the waypoints to drive
                 (None = the raceline, else the raceline shifted next to the car being passed)
        """
        cfg, frame, tac = self.config, self.h2h_frame, self.h2h_tac
        if frame.wall_dist is None:
            # No map yet: cannot tell cars from walls, so no car is followed or avoided as one.
            # Wait for it. (The simulator's map once came 3 s after the start: the ego was at
            # 3.8 m/s when the car ahead first showed up, 0.6 m in front, and touched it.)
            now = time.monotonic()
            if now - getattr(self, 'h2h_warn_t', 0.0) > 2.0:
                self.h2h_warn_t = now
                self.get_logger().warn(f'head-to-head: no map on {self.get_parameter("h2h_map_topic").value} yet, holding')
            return scan, None, 0.0, None
        if self.h2h_go_t is None:
            self.h2h_go_t = time.monotonic() + float(self.get_parameter('h2h_start_hold').value)
        if time.monotonic() < self.h2h_go_t:
            return scan, None, 0.0, None   # simulator: until the other cars' controllers are up too
        ranges, angles, range_min = scan
        lx, ly = px + self.lidar_offset * np.cos(yaw), py + self.lidar_offset * np.sin(yaw)
        t_now = t_pose - self.h2h_pose_lag   # the time this pose is really from
        self.pose_buf.append((t_now, px, py, yaw))
        if self.scan_seq != self.h2h_seq:
            # a new scan: the cars are where the scan saw them from where the ego was THEN, so
            # look the ego's pose up at the time of the scan (not the newest pose)
            self.h2h_seq, self.h2h_t = self.scan_seq, self.scan_stamp
            sx, sy, syaw = self.pose_at(self.scan_stamp)
            if self.map_obs is not None and self.get_parameter('scan_yaw_fix').value:
                lxs, lys = sx + self.lidar_offset * np.cos(syaw), sy + self.lidar_offset * np.sin(syaw)
                eps, _ = self.map_obs.scan_yaw(ranges, angles, lxs, lys, syaw)
                syaw = syaw + eps                      # about the laser: the rear axle moves with it
                sx, sy = lxs - self.lidar_offset * np.cos(syaw), lys - self.lidar_offset * np.sin(syaw)
                st = self.scan_yaw_stat
                st[0], st[1], st[2] = st[0] + 1, st[1] + eps * eps, max(st[2], abs(eps))
            self.h2h_scan_pose = (sx, sy, syaw)
            self.h2h_tracker.update(ranges, angles, sx + self.lidar_offset * np.cos(syaw),
                                    sy + self.lidar_offset * np.sin(syaw), syaw, self.scan_stamp)
        # the tracks are from the scan's time: bring their station up to the pose's time
        dt_trk = float(np.clip(t_now - self.h2h_t, 0.0, 0.3))
        for tr in self.h2h_tracker.tracks:
            if not hasattr(tr, 's_scan') or tr.t_scan != tr.t:
                tr.s_scan, tr.t_scan = tr.s, tr.t
            tr.s = (tr.s_scan + tr.vs * dt_trk) % frame.length
        c_off = cfg.EGO_CENTER
        cx, cy = px + c_off * np.cos(yaw), py + c_off * np.sin(yaw)
        tracks = self.h2h_tracker.confirmed()
        moving = sorted((tr for tr in tracks if tr.moving),
                        key=lambda tr: np.hypot(tr.c[0] - cx, tr.c[1] - cy))
        s_e, d_e = frame.frenet(cx, cy)
        tac.step(s_e, d_e, v, moving, t_pose)
        if tac.changed:
            self.get_logger().info(f'h2h -> {tac.state} {tac.info}')
        # added (h2h_cross): a thing that moves sideways. Where it will be when the ego gets to it is blocked
        # in the obstacle grid as well, from where it is now up to there (the ego's time to it + 0.2 s, at
        # its sideways speed, not through the walls), so the detour goes behind it. Bag run_1205_195528,
        # T 138.3-139.4: a box crossing the straight from right to left at 1-1.7 m/s, the plan around where
        # it was at each step went left with it, the car too, and they met 0.65 m left of the raceline.
        # On the raceline the car would have passed 0.3 m behind it. What the scan shows of it stays.
        self.h2h_extra = None
        if self.get_parameter('h2h_cross').value:
            pts = []
            sx, sy, syaw = self.h2h_scan_pose
            for tr in self.h2h_tracker.tracks:
                if not tr.crossing or not len(tr.beams) or int(tr.beams.max()) >= len(ranges):
                    continue
                gap = float(frame.wrap(tr.s - s_e))
                if not -0.5 < gap < 12.0:
                    continue
                i = int(tr.s / frame.ds) % frame.n
                room = (frame.w_left[i] - 0.1 - tr.d) if tr.vdf > 0.0 else (frame.w_right[i] - 0.1 + tr.d)
                t_arr = float(np.clip((gap - 0.3) / max(v, 1.0), 0.0, 1.5)) + 0.2
                reach = float(np.clip(abs(tr.vdf) * t_arr, 0.0, max(room, 0.0)))
                if reach < 0.05:
                    continue
                rb, ab = ranges[tr.beams], syaw + angles[tr.beams]
                bx = sx + self.lidar_offset * np.cos(syaw) + rb * np.cos(ab)
                by = sy + self.lidar_offset * np.sin(syaw) + rb * np.sin(ab)
                step = np.arange(0.05, reach + 1e-9, 0.05) * np.sign(tr.vdf)
                pts.append(np.c_[(bx[:, None] - step[None, :] * np.sin(frame.wps[i, 2])).ravel(),
                                 (by[:, None] + step[None, :] * np.cos(frame.wps[i, 2])).ravel()])
            if pts:
                self.h2h_extra = np.concatenate(pts)
        # The scan is older than the pose (up to 0.09 s with the car's 15 Hz laser: 0.35 m at
        # 4 m/s), and everything below draws it from the newest pose. Uncorrected, every wall the
        # car drives towards is drawn that much closer than it is: the car slowed for corners
        # early ("obstacle ahead": the returns were not on the map's walls any more) and stayed
        # off the walls on the wrong side of the raceline, 0.9 s per lap in the simulator with
        # the car's delays. So: where the returns ARE (from the pose the scan was taken at), seen
        # from the pose of now.
        if self.get_parameter('h2h_scan_motion').value:
            sx, sy, syaw = self.h2h_scan_pose
            ok = np.isfinite(ranges) & (ranges > max(range_min, 0.1))   # not the car's own ~0 m returns
            r0 = np.where(ok, ranges, 0.0)
            wx = sx + self.lidar_offset * np.cos(syaw) + r0 * np.cos(syaw + angles) - lx
            wy = sy + self.lidar_offset * np.sin(syaw) + r0 * np.sin(syaw + angles) - ly
            ranges = np.where(ok, np.hypot(wx, wy), ranges)
            a_now = np.arctan2(wy, wx) - yaw
            angles = np.where(ok, np.arctan2(np.sin(a_now), np.cos(a_now)), angles)
            shift = (0.0, 0.0)
        else:
            shift = (px - self.h2h_scan_pose[0], py - self.h2h_scan_pose[1])
        masked = h2h_lib.OpponentTracker.mask_scan(ranges, angles, lx, ly, yaw, moving, shift=shift,
                                                   wall=frame.clearance if frame.wall_dist is not None else None)
        # the plan starts `lat` s after the pose (latency compensation): so do the predictions
        # (tried and removed: phantom copies beside a followed car, to make it "as wide as the track".
        # In a hairpin they sit across the U next to the ego's own path, and a cost per step spent
        # near them is cheapest to escape by accelerating: +2.5 m/s^2 at 0.7 m/s over the speed cap)
        t_ahead = lat + np.arange(cfg.H + 1) * cfg.DT  # tr.s is already at the pose's time
        hold = None
        if tac.claim and tac.target is not None:
            # the ego holds the inside next to this car and is the faster one: it is for the other
            # car to leave room. Predict it staying where it is (not closing the door) and a bit
            # further away, so MPPI does not brake for a squeeze that is the other car's to avoid.
            # Real contact (the hard cost at OPP_RADIUS) still counts.
            # (further away only once the ego's nose is in front: next to a car that is still
            # ahead, the ego keeps the true distance)
            hold = {id(tac.target): -tac.side * (float(self.get_parameter('h2h_claim_room').value)
                                                 if tac.claim_ahead else 0.0)}
        close = None
        if tac.state in (tac.PASS, tac.SWITCHBACK) and tac.target is not None:
            close = {id(tac.target): min(float(self.get_parameter('h2h_pass_margin').value), cfg.OPP_MARGIN)}
        # Cars that stand still get their body in the cost too (nearest first, after the moving
        # ones). In the scan a car is only its rear box: the static obstacle code steers around a
        # 12 cm box, and scraped along the 58 x 31 cm car in front of it (an opponent that was
        # late off the start line, twice).
        cars = moving
        v_stand = np.inf
        if self.get_parameter('h2h_standing_cars').value:
            standing = sorted((tr for tr in tracks if not tr.moving and np.hypot(tr.c[0] - cx, tr.c[1] - cy) < 6.0),
                              key=lambda tr: np.hypot(tr.c[0] - cx, tr.c[1] - cy))
            wall_min = float(self.get_parameter('h2h_standing_wall').value)
            if wall_min > 0.0 and frame.wall_dist is not None:   # added: next to a wall = part of the track's edge
                standing = [tr for tr in standing if float(frame.clearance(tr.c[0], tr.c[1])) >= wall_min]
            cars = (moving + standing)[:cfg.OPP_MAX]
            # Come up to a car that stands on the track no faster than the ego can still brake,
            # down to h2h_standing_speed next to it: it may move off. (An opponent that started
            # late was reached at 3.9 m/s just as it pulled away, along the line the ego had
            # planned around it.)
            v_by = float(self.get_parameter('h2h_standing_speed').value)
            decel = float(self.get_parameter('h2h_follow_decel').value)
            for tr in standing:
                g = float(frame.wrap(tr.s - s_e))
                if -0.3 < g < 6.0 and abs(tr.d - d_e) < 1.0:
                    v_stand = min(v_stand, float(np.sqrt(v_by ** 2 + 2.0 * decel * max(g - 1.2, 0.0))))
        opp = h2h_lib.predict_opponents(frame, cars, t_ahead, cfg.OPP_MAX, hold=hold,
                                        margin=cfg.OPP_MARGIN, margins=close)
        sd = tac.sb_predict(t_ahead)
        if sd is not None and tac.target in cars[:cfg.OPP_MAX]:
            k = cars.index(tac.target)
            opp[k, :, 0], opp[k, :, 1], opp[k, :, 2] = frame.pose(sd[0], sd[1])
        if tac.sb_block and tac.target in cars[:cfg.OPP_MAX] and len(cars) < cfg.OPP_MAX:
            # SWITCHBACK before the turn-in: the inside of the defender is closed. A second body
            # next to it on that side, in a row of the cost that is not in use.
            k, tr = cars.index(tac.target), tac.target
            s_b, d_b = sd if sd is not None else (tr.s + tr.vs * t_ahead, tr.d + tr.vd * np.minimum(t_ahead, 0.5))
            # ... while the defender is before its apex. After it that side is the cut-back: the
            # body there, 1 s ahead in the plan, stood in the way out of the corner, and the ego
            # braked at the turn-in (1.8 m/s through an apex good for 2.5).
            pre = np.asarray(frame.wrap(np.asarray(s_b) - (tac.corner['s_apex'] - 0.5))) < 0.0
            if pre.any():
                x_b, y_b, yaw_b = frame.pose(s_b, d_b + tac.corner['inside'] * float(self.get_parameter('h2h_sb_block').value))
                opp[len(cars), :, 0] = np.where(pre, x_b, opp[len(cars), :, 0])
                opp[len(cars), :, 1] = np.where(pre, y_b, opp[len(cars), :, 1])
                opp[len(cars), :, 2] = np.where(pre, yaw_b, opp[len(cars), :, 2])
                opp[len(cars), :, 3] = opp[k, :, 3]
        wps = None
        lane_line = False
        self.h2h_dref = 0.0
        if tac.state == tac.SWITCHBACK:
            wps = self.h2h_attack_wps   # index-aligned with the raceline: just another line
            o = tac.sb_offsets(self.h2h_attack_d, s_e, d_e, v)
            self.h2h_dref = float((self.h2h_attack_d if o is None else o)[int(s_e / frame.ds) % frame.n])
            if o is not None:
                # the cut-back: the late-apex line, further in where the defender is next to it
                wps = self.waypoints.copy()
                wps[:, 0] -= o * np.sin(wps[:, 2])
                wps[:, 1] += o * np.cos(wps[:, 2])
                wps[:, 2] = np.arctan2(np.roll(wps[:, 1], -1) - np.roll(wps[:, 1], 1),
                                       np.roll(wps[:, 0], -1) - np.roll(wps[:, 0], 1))
                # ... at the late-apex line's speeds. (With a speed profile of its own, made every
                # step from where the car is, the lane was 0.4-0.6 m/s slower out of the corner
                # than the line it follows within 0.3 m: the ego left the corner slower than
                # the car it was cutting under.)
                wps[:, 3] = self.h2h_attack_wps[:, 3]
                lane_line = True
        elif tac.state == tac.PASS:
            # the raceline shifted sideways around where the opponent will be when the ego gets there
            s_wp = np.arange(frame.n) * frame.ds
            ahead = frame.wrap(s_wp - s_e)
            o = tac.ref_offsets(s_wp, np.maximum(ahead, 0.0) / max(v, 1.0), v=v)
            # leave the ego's own sideways position at 0.2 m per m at most: a line that jumps
            # sideways under the car makes MPPI brake instead of steer (and 0.35 m per m at
            # 3.5 m/s is 1.2 m/s sideways, more than the tires hold while accelerating).
            # Measured from where the car is (not from the raceline), so a line that changes
            # sides crosses over at the same rate; then inside the track again at every station.
            o = tac.shape(o, s_e, d_e, v=v)
            wps = self.waypoints.copy()
            wps[:, 0] -= o * np.sin(wps[:, 2])
            wps[:, 1] += o * np.cos(wps[:, 2])
            wps[:, 2] = np.arctan2(np.roll(wps[:, 1], -1) - np.roll(wps[:, 1], 1),
                                   np.roll(wps[:, 0], -1) - np.roll(wps[:, 0], 1))
        if wps is not None:
            self.h2h_merge = True
        elif self.h2h_merge:
            # Back from a pass / switchback line, the ego is still up to half a meter beside the
            # raceline. Do not snap the reference back under it (that swung the car across the
            # track): start the reference where the car is and bring it in over a few meters.
            if abs(d_e) < 0.12 and tac.hold is None:
                self.h2h_merge = False
            else:
                ahead = frame.wrap(np.arange(frame.n) * frame.ds - s_e)
                length = max(4.0, 1.5 * v)
                # tac.hold: dropping back next to a car after a pass that was given up. Stay on
                # this side until behind it; merging at once steers into its tail.
                hold = tac.hold or 0.0
                o = d_e * (1.0 - h2h_lib._smoothstep(np.clip(ahead - hold, 0.0, None) / length))
                # Behind the car: its own position for 2 m, then back to the raceline over 3 m.
                # (It used to drop to the raceline 1 m behind the car: what is behind is not
                # driven, but that step is a hairpin to the speed profile, v_min there, and with
                # the acceleration limit forward from it 2.8 m/s where the car is. Every merge
                # after a pass or a switchback was driven at 3 m/s down a 4 m/s straight.)
                o = np.where(ahead < 0.0, d_e * (1.0 - h2h_lib._smoothstep((-ahead - 2.0) / 3.0)), o)
                o = tac.clamp(o)
                wps = self.waypoints.copy()
                wps[:, 0] -= o * np.sin(wps[:, 2])
                wps[:, 1] += o * np.cos(wps[:, 2])
                wps[:, 2] = np.arctan2(np.roll(wps[:, 1], -1) - np.roll(wps[:, 1], 1),
                                       np.roll(wps[:, 0], -1) - np.roll(wps[:, 0], 1))
        if wps is not None and wps is not self.h2h_attack_wps and not lane_line:
            # a shifted line has its own bends (where it leaves and rejoins the raceline): give it
            # its own corner speeds, and never more than the raceline's at the same place. With the
            # raceline's speeds copied over, the car arrived at a bend on the passing line too fast.
            xy_p = wps[:, :2]
            if self.get_parameter('h2h_pass_profile_fix').value and isinstance(o, np.ndarray):
                # added: ... but not for the bend BEHIND the car. The line starts at the car's own offset and
                # joins the raceline behind it: a bend of 0.2 1/m half a meter behind a car that is 0.15 m off
                # the raceline, 4.5 m/s there, and with the acceleration limit forward from it 5.0-5.5 m/s for
                # the next 2 m where the raceline has 7.3-7.6 (run_1206_174056, T 1336-1338: a pass on the
                # straight driven at 5.5-6 m/s, given up as "not getting alongside"). For the speeds the line
                # behind the car keeps the car's offset.
                ah = frame.wrap(np.arange(frame.n) * frame.ds - s_e)
                o_p = np.where((ah < 0.0) & (ah > -20.0), o[int(s_e / frame.ds) % frame.n], o)
                xy_p = np.c_[self.waypoints[:, 0] - o_p * np.sin(self.waypoints[:, 2]),
                             self.waypoints[:, 1] + o_p * np.cos(self.waypoints[:, 2])]
            v_line = lines_lib.speed_profile(xy_p, **self.h2h_limits) * self.h2h_speed_scale
            wps[:, 3] = np.minimum(wps[:, 3], np.clip(v_line, 0.0, cfg.MAX_SPEED))
        if self.h2h_log is not None:
            tr = tac.target
            self.h2h_log.write(
                f'{t_pose:.3f},{tac.state},{tac.side},{s_e:.2f},{d_e:.2f},{v:.2f},{tac.gap:.2f},'
                f'{tr.d if tr else np.nan:.2f},{tr.vs if tr else np.nan:.2f},{tac.v_cap:.2f},'
                f'{tac.d_pass:.2f},{len(moving)},{self.last_cmd[0]:.2f},{self.last_cmd[1]:.3f},{dt_trk:.3f},'
                + '{:.2f},{:.2f},{:.2f},{:.2f},{:.2f}'.format(*getattr(self, 'h2h_dbg', (1.0, 0.0, 0.0, 1.0, -1.0)))  # of the last step
                + f',{tac.sb_lead:.2f},{tac.sb_slow:.2f},{tac.cs_use if tac.cs_use is not None else np.nan:.3f}'
                + ',{:.2f},{:.2f},{:.2f},{:.1f}'.format(tac.sb_dbg[0], tac.sb_dbg[1], tac.sb_vin, tac.sb_dbg[3]) + f',{getattr(self, "h2h_dref", 0.0):.2f}'
                + f',{1e3 * getattr(self, "pose_age", np.nan):.0f},{1e3 * getattr(self, "step_time", np.nan):.0f}\n')
        now = time.monotonic()
        if now - self.h2h_pub_t > 0.05:  # 20 Hz: markers for the viewer, the nearest car as odometry
            self.h2h_pub_t = now
            self.h2h_publish(tracks, moving, wps)
        return (masked, angles, range_min), opp, min(tac.v_cap, v_stand), wps

    def h2h_publish(self, tracks, moving, wps):
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for i, tr in enumerate(tracks):
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.ns, m.id, m.type, m.action = 'h2h', i, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(tr.c[0]), float(tr.c[1]), 0.15
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.35
            m.scale.z = 0.3
            m.color = (ColorRGBA(r=1.0, g=0.2, b=0.2, a=0.7) if tr.moving
                       else ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.5))  # red = moving car, grey = standing
            arr.markers.append(m)
        def strip(mid, pts, color, width, ns='h2h_lines'):
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.ns, m.id, m.type, m.action = ns, mid, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = width
            m.color = color
            m.points = [Point(x=float(x), y=float(y), z=0.02) for x, y in pts]
            return m

        # the lines, for the viewer: raceline (white) and, per corner, the late-apex line (blue)
        rl = self.waypoints[:, :2]
        arr.markers.append(strip(0, np.vstack([rl, rl[:1]]), ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.6), 0.03))
        if self.h2h_attack_wps is not None:
            ds_w, n_w = self.h2h_frame.ds, len(rl)
            for j, c in enumerate(self.h2h_tac.corners):
                i0, i1 = int(c['s_split'] / ds_w), int(c['s_end'] / ds_w)
                seg = (i0 + np.arange((i1 - i0) % n_w + 1)) % n_w
                arr.markers.append(strip(1 + j, self.h2h_attack_wps[seg, :2], ColorRGBA(r=0.1, g=0.5, b=1.0, a=0.9), 0.04))
        # what the tactician is doing, above the ego
        tac = self.h2h_tac
        txt = Marker()
        txt.header.frame_id, txt.header.stamp = 'map', stamp
        txt.ns, txt.id, txt.type, txt.action = 'h2h_state', 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        ex, ey = self.pose_buf[-1][1], self.pose_buf[-1][2]
        txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = float(ex), float(ey) + 0.6, 0.6
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.35
        txt.color = {'SWITCHBACK': ColorRGBA(r=0.1, g=0.5, b=1.0, a=1.0), 'PASS': ColorRGBA(r=1.0, g=0.0, b=1.0, a=1.0),
                     'FOLLOW': ColorRGBA(r=1.0, g=0.6, b=0.0, a=1.0)}.get(tac.state, ColorRGBA(r=0.2, g=0.8, b=0.2, a=1.0))
        txt.text = tac.state
        arr.markers.append(txt)
        if wps is not None:  # the passing line (magenta)
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.ns, m.id, m.type, m.action = 'h2h_line', 0, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 0.05
            m.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.9)
            m.points = [Point(x=float(x), y=float(y), z=0.05) for x, y in wps[:, :2]] \
                + [Point(x=float(wps[0, 0]), y=float(wps[0, 1]), z=0.05)]
            arr.markers.append(m)
        self.h2h_marker_pub.publish(arr)
        if moving:
            tr = moving[0]
            od = Odometry()
            od.header.frame_id, od.header.stamp = 'map', stamp
            od.pose.pose.position.x, od.pose.pose.position.y = float(tr.c[0]), float(tr.c[1])
            od.twist.twist.linear.x, od.twist.twist.linear.y = float(tr.x[2]), float(tr.x[3])
            self.h2h_track_pub.publish(od)

    def pose_at(self, t):
        """added (head-to-head): the ego pose (x, y, yaw) at time t from the recent poses"""
        buf = self.pose_buf
        if t <= buf[0][0]:
            return buf[0][1:]
        if t >= buf[-1][0]:
            return buf[-1][1:]
        for i in range(len(buf) - 1, 0, -1):
            if buf[i - 1][0] <= t:
                (t0, x0, y0, a0), (t1, x1, y1, a1) = buf[i - 1], buf[i]
                f = (t - t0) / max(t1 - t0, 1e-6)
                da = np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))
                return x0 + f * (x1 - x0), y0 + f * (y1 - y0), a0 + f * da
        return buf[-1][1:]

    def next_key(self):
        """added: the next of the pre-made random keys (numpy, no GPU op)"""
        key = self.keys[self.key_i % len(self.keys)]
        self.key_i += 1
        return key

    def scan_callback(self, msg):
        """added: keep the newest scan (ranges + beam angles) for the obstacle grid"""
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + msg.angle_increment * np.arange(len(ranges))
        self.scan = (ranges, angles, float(msg.range_min))
        self.scan_seq += 1
        self.scan_stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    def map_callback(self, msg):
        """added (use_map_prior): the static map; from here on the obstacle grid uses MapObstacles"""
        gp = lambda k: float(self.get_parameter(k).value)
        self.map_obs = MapObstacles.from_occupancy_grid(msg, depth=gp('obstacle_depth'),
                                                        decay=gp('obstacle_decay'),
                                                        mem_range=gp('obstacle_range'),
                                                        wall_margin=gp('obstacle_wall_margin'))
        self.get_logger().info(f'map prior: {msg.info.width} x {msg.info.height} cells at '
                               f'{msg.info.resolution} m, {int(self.map_obs.wall.sum())} wall/unknown, '
                               f'wall margin {self.map_obs.wall_margin:.2f} m')

    def speed_callback(self, msg):
        """real car only: forward speed from the VESC odometry"""
        self.measured_speed = msg.twist.twist.linear.x

    def publish_markers(self, frame, x0, ref, X, w, n_show=50):
        cfg = self.config
        now = self.get_clock().now().to_msg()
        X = np.asarray(X)
        w0 = np.asarray(w)[:, 0]
        n_samples = max(0, min(int(self.get_parameter('visualize_samples').value), n_show, cfg.T))
        idx = np.linspace(0, cfg.T - 1, n_samples).astype(int)
        w_show = w0[idx] / (w0[idx].max() + 1e-12) if n_samples else w0[idx]

        def line(mid, pts, color, width):
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, now
            m.ns, m.id, m.type, m.action = 'mppi', mid, Marker.LINE_STRIP, Marker.ADD
            m.scale.x = width
            m.pose.orientation.w = 1.0
            m.color = color
            m.points = [Point(x=float(px), y=float(py), z=0.05) for px, py in pts]  # above the map plane
            return m

        arr = MarkerArray()
        for i, (k, s) in enumerate(zip(idx, w_show)):
            # low weight: blue and faint, high weight: red and opaque
            arr.markers.append(line(i, X[k, :, :2], ColorRGBA(r=float(s), g=0.2, b=float(1 - s),
                                                             a=float(0.3 + 0.7 * s)), 0.04))
        arr.markers.append(line(n_show, ref[:, :2], ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0), 0.10))
        if getattr(self, 'last_bent_path', None) is not None:  # added: planned detour (cyan)
            arr.markers.append(line(n_show + 2, self.last_bent_path,
                                    ColorRGBA(r=0.0, g=0.8, b=1.0, a=0.8), 0.05))
        nominal = np.asarray(_simulate_jit(x0, self.U, cfg))
        arr.markers.append(line(n_show + 1, nominal[:, :2], ColorRGBA(r=1.0, g=0.8, b=0.0, a=1.0), 0.10))
        self.vis_pub.publish(arr)

    def calc_ref_trajectory(self, x0, cx, cy, cyaw, cv):
        """
        Calculate interpolated reference trajectory for H steps: [x, y, yaw, v]

        :param x0: current state [p_x, p_y, yaw, v]
        :param cx: Course X-Position
        :param cy: Course y-Position
        :param cyaw: Course Heading
        :param cv: speed profile
        :return: reference trajectory ref (H+1 x NX)
        """
        return calc_interpolated_ref_trajectory(
            x0[0], x0[1],
            cx, cy, cyaw, cv,
            self.config.DT,
            self.config.H
        )


def main(args=None):
    rclpy.init(args=args)
    print("MPPI Initialized")
    mppi_node = MPPI()
    try:
        rclpy.spin(mppi_node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C: stop quietly
    finally:
        mppi_node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
