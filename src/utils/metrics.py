# src/utils/metrics.py
import numpy as np


def calculate_recovery_time(D_history, tau, t_shock):
    """
    PAPER definition (robust):
    1) Find first degradation time t_deg >= t_shock such that D(t_deg) > tau.
       If never degrades -> return 0.
    2) Find first recovery time t_rec > t_deg such that D(t_rec) <= tau.
       If never recovers -> return -1.
    3) Recovery time = t_rec - t_deg.
    """
    D = np.asarray(D_history, dtype=float).reshape(-1)
    T = D.size
    if T == 0:
        return -1
    if t_shock < 0 or t_shock >= T:
        return -1

    # Find first time it becomes degraded after shock
    t_deg = None
    for t in range(t_shock, T):
        if D[t] > tau:
            t_deg = t
            break

    # Never degraded => recovery time is 0 by definition
    if t_deg is None:
        return 0

    # Find first time it recovers after degradation
    for t in range(t_deg + 1, T):
        if D[t] <= tau:
            return t - t_deg

    # Degraded but never recovered within horizon
    return -1


def calculate_p_deg(D_history, tau, start_t=0):
    """
    PAPER definition:
    P_deg = fraction of timesteps in [start_t, T) with D(t) > tau.
    (Not binary.)
    """
    D = np.asarray(D_history, dtype=float).reshape(-1)
    if D.size == 0:
        return 0.0

    start_t = max(0, int(start_t))
    if start_t >= D.size:
        return 0.0

    segment = D[start_t:]
    return float(np.mean(segment > tau))


def calculate_final_D(D_history):
    D = np.asarray(D_history, dtype=float).reshape(-1)
    return float(D[-1]) if D.size else 0.0


def calculate_avg_delta_t_per_step(time_taken, time_horizon):
    if time_horizon <= 0:
        return 0.0
    return (float(time_taken) / float(time_horizon)) * 1000.0
