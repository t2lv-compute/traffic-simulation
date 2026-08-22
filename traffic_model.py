import csv
import numpy as np
import collections

try:
    from numba import njit as _numba_njit
    def _njit(fn): return _numba_njit(fn, cache=True)
except ImportError:
    def _njit(fn): return fn

# ==========================================
# Physical / IDM Parameters (defaults)
# ==========================================
CELL_M      = 7.5
DT          = 0.1
CAR_LEN_M   = 4.5

IDM_V0      = 30.0
IDM_T       = 1.5
IDM_A       = 1.5
IDM_B       = 3.0
IDM_S0      = 2.0
IDM_DELTA   = 4

TAU_MEAN    = 1.2
TAU_STD     = 0.25
NOISE_GAP   = 0.08
NOISE_DV    = 0.05
K_GAP       = 0.5

V_MAX       = IDM_V0
P_ACC       = 0.0
CAR_GAP     = 3
MA_WINDOW   = 20
ROAD_CELLS_DEFAULT = 220
RANDOM_SEED        = 42

_IDM_SQRT_AB = 2.0 * np.sqrt(IDM_A * IDM_B)


@_njit
def _step_kernel(
    pos, vel, v0_arr, T_arr, acc_out,
    human_idx, h_tau, h_wptr, h_step_count, hbuf_gap, hbuf_dv,
    center_idx, center_k,
    is_human_mask,
    path_len_m,
    idm_s0, idm_a, idm_b, idm_delta, idm_sqrt_ab,
    dt, car_len_m, noise_gap_std, noise_dv_std,
):
    n = len(pos)

    # leader indices via roll(1): leader of car i is car (i-1) % n
    leader_pos = np.empty(n)
    leader_vel = np.empty(n)
    leader_pos[0] = pos[n - 1]
    leader_vel[0] = vel[n - 1]
    for i in range(1, n):
        leader_pos[i] = pos[i - 1]
        leader_vel[i] = vel[i - 1]

    raw_gap = np.empty(n)
    for i in range(n):
        g = (leader_pos[i] - pos[i]) % path_len_m - car_len_m
        raw_gap[i] = g if g > 0.01 else 0.01
    raw_dv = vel - leader_vel

    # IDM for all cars (ACC cars use this directly; humans overwritten below)
    s_star = idm_s0 + np.maximum(0.0, vel * T_arr + (vel * raw_dv) / idm_sqrt_ab)
    acc = idm_a * (1.0 - (vel / np.maximum(0.01, v0_arr)) ** idm_delta - (s_star / raw_gap) ** 2)

    # noisy inputs for humans
    noise_gap = np.empty(n)
    noise_dv  = np.empty(n)
    for i in range(n):
        ng = raw_gap[i] * (1.0 + noise_gap_std * np.random.randn())
        noise_gap[i] = ng if ng > 0.01 else 0.01
        noise_dv[i]  = raw_dv[i] * (1.0 + noise_dv_std * np.random.randn())

    # human ring-buffer delay
    nh = len(human_idx)
    if nh > 0:
        for j in range(nh):
            hi = human_idx[j]
            hbuf_gap[j, h_wptr[j]] = noise_gap[hi]
            hbuf_dv[j,  h_wptr[j]] = noise_dv[hi]

        for j in range(nh):
            hi = human_idx[j]
            if h_step_count[j] >= h_tau[j]:
                read_i = (h_wptr[j] + 1) % h_tau[j]
            else:
                read_i = h_wptr[j]
            dg = hbuf_gap[j, read_i]
            ddv = hbuf_dv[j, read_i]
            if dg < 0.01:
                dg = 0.01
            v_h  = vel[hi]
            t_h  = T_arr[hi]
            v0_h = v0_arr[hi]
            s_h  = idm_s0 + max(0.0, v_h * t_h + v_h * ddv / idm_sqrt_ab)
            acc[hi] = idm_a * (1.0 - (v_h / max(0.01, v0_h)) ** idm_delta - (s_h / dg) ** 2)

        for j in range(nh):
            h_wptr[j] = (h_wptr[j] + 1) % h_tau[j]
            if h_step_count[j] < h_tau[j]:
                h_step_count[j] += 1

    # center ACC gap-balance
    nc = len(center_idx)
    if nc > 0:
        for j in range(nc):
            ci = center_idx[j]
            ri = (ci + 1) % n
            acc[ci] += center_k[ci] * (raw_gap[ci] - raw_gap[ri])

    # emergency brake + clip
    emg_thresh = idm_s0 * 0.5
    max_decel  = -idm_b * 2.0
    max_accel  = idm_a * 1.5
    for i in range(n):
        if raw_gap[i] < emg_thresh and acc[i] > max_decel:
            acc[i] = max_decel
        if acc[i] < max_decel:
            acc[i] = max_decel
        elif acc[i] > max_accel:
            acc[i] = max_accel

    # integrate
    new_v = np.maximum(0.0, vel + acc * dt)
    new_p = np.empty(n)
    for i in range(n):
        dp = vel[i] * dt + 0.5 * acc[i] * dt * dt
        if dp < 0.0:
            dp = 0.0
        new_p[i] = (pos[i] + dp) % path_len_m

    # write acc
    for i in range(n):
        acc_out[i] = acc[i]

    # collision fix
    ldr_p = np.empty(n)
    ldr_v = np.empty(n)
    ldr_p[0] = new_p[n - 1]
    ldr_v[0] = new_v[n - 1]
    for i in range(1, n):
        ldr_p[i] = new_p[i - 1]
        ldr_v[i] = new_v[i - 1]

    buffer = 1.0
    for i in range(n):
        gap_c = (ldr_p[i] - new_p[i]) % path_len_m - car_len_m
        if gap_c < buffer:
            new_p[i] = (ldr_p[i] - car_len_m - buffer) % path_len_m
            if is_human_mask[i]:
                new_v[i] = ldr_v[i] * 0.90
            elif new_v[i] > ldr_v[i]:
                new_v[i] = ldr_v[i]

    return new_p, new_v


# ==========================================
# Road Geometry
# ==========================================
def create_rect_path(x_range, y_range):
    x1, x2 = x_range
    y1, y2 = y_range
    bottom = [(x, y1) for x in range(x1, x2)]
    right  = [(x2, y) for y in range(y1, y2)]
    top    = [(x, y2) for x in range(x2, x1, -1)]
    left   = [(x1, y) for y in range(y2, y1, -1)]
    return bottom + right + top + left


def make_path(cells, grid_x=(0, 130), grid_y=(0, 65)):
    total = cells // 2
    H  = max(4, int(total * 3 / 11))
    W  = total - H
    cx = (grid_x[0] + grid_x[1]) // 2
    cy = (grid_y[0] + grid_y[1]) // 2
    x1 = max(grid_x[0] + 1, cx - W // 2)
    x2 = min(grid_x[1] - 1, x1 + W)
    y1 = max(grid_y[0] + 1, cy - H // 2)
    y2 = min(grid_y[1] - 1, y1 + H)
    return create_rect_path((x1, x2), (y1, y2))


def make_linear_path(cells, grid_x=(0, 130), grid_y=(0, 65)):
    cx = (grid_x[0] + grid_x[1]) // 2
    cy = (grid_y[0] + grid_y[1]) // 2
    x1 = max(grid_x[0] + 1, cx - cells // 2)
    x2 = min(grid_x[1] - 1, x1 + cells)
    return [(x, cy) for x in range(x1, x2)]


# ==========================================
# IDM acceleration functions
# ==========================================
def _idm_accel(vel, gap, dv, v0, T, s0=IDM_S0, a=IDM_A, b=IDM_B, delta=IDM_DELTA):
    gap    = max(0.01, gap)
    s_star = s0 + max(0.0, vel * T + vel * dv / (2.0 * np.sqrt(a * b)))
    return a * (1.0 - (vel / max(0.01, v0)) ** delta - (s_star / gap) ** 2)


def _center_accel(vel, gap_front, dv_front, gap_rear, v0, T):
    base    = _idm_accel(vel, gap_front, dv_front, v0, T)
    balance = K_GAP * (gap_front - gap_rear)
    return base + balance


# ==========================================
# Simulation Classes
# ==========================================
class Car:
    _id_counter = 0

    def __init__(self, route_path, start_pos_m, mode="human", v0=IDM_V0, T=IDM_T):
        self.id          = Car._id_counter
        Car._id_counter += 1
        self.route_path  = route_path
        self.path_len_m  = len(route_path) * CELL_M
        self.pos         = start_pos_m % self.path_len_m
        self.vel         = v0 * (0.6 + 0.3 * np.random.rand())
        self.acc         = 0.0
        self.mode        = mode
        self.is_acc      = (mode != "human")
        self.v0          = v0
        self.T           = T
        self.prev_pos    = self.pos

        if mode == "human":
            self.v0        = 22.0 + np.random.beta(4, 4) * 16.0
            tau_s          = max(DT, np.random.normal(TAU_MEAN, TAU_STD))
            self.tau_steps = max(1, round(tau_s / DT))
        else:
            self.tau_steps = 0

        self._delay_buf = collections.deque(maxlen=max(1, self.tau_steps))

    def arc_to_float_idx(self):
        return (self.pos / CELL_M) % len(self.route_path)

    def get_coords(self, offset=0):
        idx = round(self.arc_to_float_idx() + offset) % len(self.route_path)
        return self.route_path[int(idx)]

    def interp_px_coords(self, grid_to_px_fn, float_idx):
        L    = len(self.route_path)
        lo   = int(float_idx) % L
        hi   = (lo + 1) % L
        frac = float_idx - int(float_idx)
        lx, ly = grid_to_px_fn(*self.route_path[lo])
        hx, hy = grid_to_px_fn(*self.route_path[hi])
        return int(lx + frac * (hx - lx)), int(ly + frac * (hy - ly))

    def snapshot(self):
        self.prev_pos = self.pos


class NaSchNetwork:
    """IDM-based continuous traffic network."""

    def __init__(self, path, v_max, car_gap, p_acc=0, mode="default", spawn_offset=0.0):
        self.path        = path
        self.path_len_m  = len(path) * CELL_M
        self.v0          = float(v_max)
        self.v_max       = float(v_max)
        self.p_acc       = float(p_acc)
        self.mode        = mode
        self.cars        = []
        self._sync_objects = True  # set False in headless to skip car-object sync

        spacing_m  = max(CAR_LEN_M + 1.0, car_gap * CELL_M)
        offset_m   = float(spawn_offset) * self.path_len_m
        pos = 0.0
        while pos < self.path_len_m:
            car_mode = self._assign_mode(p_acc, mode)
            T        = self._T_for_mode(car_mode)
            self.cars.append(Car(path, (pos + offset_m) % self.path_len_m,
                                 mode=car_mode, v0=self.v0, T=T))
            pos += spacing_m

        self._sort_cars()
        n = len(self.cars)
        for i, car in enumerate(self.cars):
            leader = self.cars[(i - 1) % n]
            gap    = (leader.pos - car.pos) % self.path_len_m - CAR_LEN_M
            car.vel = min(car.v0, max(0.0, gap / max(car.T, 0.1)))

        # precompute constant per-car arrays
        self._v0_arr = np.array([c.v0  for c in self.cars], dtype=np.float64)
        self._T_arr  = np.array([c.T   for c in self.cars], dtype=np.float64)
        self._human_idx  = np.array([i for i, c in enumerate(self.cars) if c.mode == "human"],  dtype=np.intp)
        self._center_idx = np.array([i for i, c in enumerate(self.cars) if c.mode.startswith("center")], dtype=np.intp)
        self._center_k   = np.array(
            [float(c.mode.split()[1]) if c.mode.startswith("center") else K_GAP for c in self.cars],
            dtype=np.float64,
        )
        self._is_human_mask = np.zeros(n, dtype=bool)
        self._is_human_mask[self._human_idx] = True

        # live state arrays (kept in sync with car objects)
        self.pos_arr = np.array([c.pos for c in self.cars], dtype=np.float64)
        self.vel_arr = np.array([c.vel for c in self.cars], dtype=np.float64)
        self.acc_arr = np.zeros(n, dtype=np.float64)

        # vectorized delay buffer for human cars
        nh = len(self._human_idx)
        if nh > 0:
            h_taus = np.array([self.cars[i].tau_steps for i in self._human_idx], dtype=np.intp)
            max_tau = int(h_taus.max())
            self._h_tau        = h_taus                              # (nh,) per-car delay depth
            self._h_wptr       = np.zeros(nh, dtype=np.intp)        # ring-buffer write pointers
            self._h_step_count = np.zeros(nh, dtype=np.intp)        # steps written so far (capped)
            self._hbuf_gap     = np.zeros((nh, max_tau), dtype=np.float64)
            self._hbuf_dv      = np.zeros((nh, max_tau), dtype=np.float64)
            self._h_arange     = np.arange(nh, dtype=np.intp)       # cached index array
        else:
            self._h_tau        = np.empty(0, dtype=np.intp)
            self._h_wptr       = np.empty(0, dtype=np.intp)
            self._h_step_count = np.empty(0, dtype=np.intp)
            self._hbuf_gap     = np.empty((0, 1), dtype=np.float64)
            self._hbuf_dv      = np.empty((0, 1), dtype=np.float64)
            self._h_arange     = None

    def _assign_mode(self, p_acc, net_mode):
        if net_mode == "default":
            return "human"
        return net_mode if np.random.rand() < p_acc else "human"

    def _T_for_mode(self, car_mode):
        if car_mode.startswith("timegap"):
            try:
                return float(car_mode.split()[1])
            except (ValueError, IndexError):
                return IDM_T
        return IDM_T

    def _sort_cars(self):
        self.cars.sort(key=lambda c: c.pos, reverse=True)

    def step(self):
        if len(self.cars) == 0:
            return

        new_p, new_v = _step_kernel(
            self.pos_arr, self.vel_arr, self._v0_arr, self._T_arr, self.acc_arr,
            self._human_idx, self._h_tau, self._h_wptr, self._h_step_count,
            self._hbuf_gap, self._hbuf_dv,
            self._center_idx, self._center_k,
            self._is_human_mask,
            self.path_len_m,
            IDM_S0, IDM_A, IDM_B, float(IDM_DELTA), _IDM_SQRT_AB,
            DT, CAR_LEN_M, NOISE_GAP, NOISE_DV,
        )

        np.copyto(self.pos_arr, new_p)
        np.copyto(self.vel_arr, new_v)

        if self._sync_objects:
            acc = self.acc_arr
            for i, car in enumerate(self.cars):
                car.acc = float(acc[i])
                car.vel = float(new_v[i])
                car.pos = float(new_p[i])


# ==========================================
# Linear (open) network
# ==========================================
class LinearNetwork:
    """Open road: cars spawn at left entrance, despawn at right exit."""

    def __init__(self, path, v_max, car_gap, p_acc=0, mode="default"):
        self.path       = path
        self.path_len_m = len(path) * CELL_M
        self.v0         = float(v_max)
        self.v_max      = float(v_max)
        self.p_acc      = float(p_acc)
        self.mode       = mode
        self._sync_objects = True
        self.cars = []

        spacing_m = max(CAR_LEN_M + 2.0, car_gap * CELL_M)
        # spawn interval: time for one spacing to pass at free-flow speed
        self._spawn_interval = max(1, int(spacing_m / (max(1.0, v_max) * DT)))
        self._spawn_timer    = 0

        self._init_gap = max(0.01, spacing_m - CAR_LEN_M)

        pos = spacing_m
        while pos < self.path_len_m - spacing_m:
            car_mode = self._assign_mode(p_acc, mode)
            T = self._T_for_mode(car_mode)
            c = Car(path, pos, mode=car_mode, v0=self.v0, T=T)
            c.vel = min(c.v0, max(0.0, self._init_gap / max(T, 0.1)))
            self.cars.append(c)
            pos += spacing_m

        self._update_arrays()

    def _assign_mode(self, p_acc, net_mode):
        if net_mode == "default":
            return "human"
        return net_mode if np.random.rand() < p_acc else "human"

    def _T_for_mode(self, car_mode):
        if car_mode.startswith("timegap"):
            try:
                return float(car_mode.split()[1])
            except (ValueError, IndexError):
                return IDM_T
        return IDM_T

    def _update_arrays(self):
        if self.cars:
            self.pos_arr = np.array([c.pos for c in self.cars], dtype=np.float64)
            self.vel_arr = np.array([c.vel for c in self.cars], dtype=np.float64)
            self.acc_arr = np.array([c.acc for c in self.cars], dtype=np.float64)
        else:
            self.pos_arr = np.zeros(0, dtype=np.float64)
            self.vel_arr = np.zeros(0, dtype=np.float64)
            self.acc_arr = np.zeros(0, dtype=np.float64)

    def step(self):
        self.cars.sort(key=lambda c: c.pos, reverse=True)
        n = len(self.cars)
        accs = np.zeros(n)

        for i, car in enumerate(self.cars):
            if i == 0:
                gap = 9999.0
                dv  = 0.0
            else:
                leader = self.cars[i - 1]
                gap    = max(IDM_S0, leader.pos - car.pos - CAR_LEN_M)
                dv     = car.vel - leader.vel
            s_star  = IDM_S0 + max(0.0, car.vel * car.T + car.vel * dv / _IDM_SQRT_AB)
            a       = IDM_A * (1.0 - (car.vel / max(0.01, car.v0))**IDM_DELTA - (s_star / gap)**2)
            accs[i] = max(-IDM_B * 2.0, min(IDM_A * 1.5, a))

        for i, car in enumerate(self.cars):
            car.acc = float(accs[i])
            dp      = car.vel * DT + 0.5 * car.acc * DT * DT
            car.pos = car.pos + max(0.0, dp)
            car.vel = max(0.0, car.vel + car.acc * DT)

        # collision fix: clamp rear cars so they can't overlap their leader
        for i in range(1, n):
            leader = self.cars[i - 1]
            max_pos = leader.pos - CAR_LEN_M - 1.0
            if self.cars[i].pos > max_pos:
                self.cars[i].pos = max_pos
                self.cars[i].vel = min(self.cars[i].vel, leader.vel * 0.95)

        exit_thresh = self.path_len_m - CAR_LEN_M
        self.cars = [c for c in self.cars if c.pos < exit_thresh]

        self._spawn_timer += 1
        if self._spawn_timer >= self._spawn_interval:
            self._spawn_timer = 0
            rear_pos = self.cars[-1].pos if self.cars else self.path_len_m
            min_gap  = IDM_S0 + CAR_LEN_M
            if rear_pos >= min_gap:
                car_mode = self._assign_mode(self.p_acc, self.mode)
                T        = self._T_for_mode(car_mode)
                new_car  = Car(self.path, 0.0, mode=car_mode, v0=self.v0, T=T)
                new_car.vel = min(new_car.v0, max(0.0, self._init_gap / max(T, 0.1)))
                self.cars.append(new_car)

        self._update_arrays()


# ==========================================
# Headless runner
# ==========================================
def run_headless(
    steps,
    v_max=V_MAX,
    car_gap=CAR_GAP,
    p_acc=P_ACC,
    road_cells=ROAD_CELLS_DEFAULT,
    output_file=None,
    ma_window=MA_WINDOW,
    save=True,
    mode="default",
    precomputed_path=None,
    seed=RANDOM_SEED,
    collect_gaps=False,
    gap_warmup=0,
    collect_accs=False,
):
    """Run simulation headless; saves CSV or returns dict depending on `save`."""
    if seed is not None:
        np.random.seed(seed)
    path = precomputed_path if precomputed_path is not None else make_path(road_cells)
    sim  = NaSchNetwork(path, v_max, car_gap, p_acc, mode=mode)
    sim._sync_objects = False  # skip car-object sync; arrays are authoritative

    n        = len(sim.cars)
    avg_vs   = np.empty(steps, dtype=np.float64)
    std_devs = np.empty(steps, dtype=np.float64)
    avg_accs = np.empty(steps, dtype=np.float64)
    fuel_prx = np.empty(steps, dtype=np.float64)

    gap_samples = [] if collect_gaps else None
    acc_samples = [] if collect_accs else None

    # precompute ACC car index array for vectorized sampling
    acc_idx_arr = np.array([j for j, c in enumerate(sim.cars) if c.is_acc], dtype=np.intp)

    for i in range(steps):
        sim.step()
        vel = sim.vel_arr
        acc = sim.acc_arr
        avg_vs[i]   = vel.mean()
        std_devs[i] = vel.std()
        avg_accs[i] = acc.mean()
        fuel_prx[i] = np.maximum(0.0, acc).mean()

        if collect_gaps and i >= gap_warmup and i % 50 == 0 and len(acc_idx_arr):
            ldr_idx   = (acc_idx_arr - 1) % n
            bumper_g  = (sim.pos_arr[ldr_idx] - sim.pos_arr[acc_idx_arr]) % sim.path_len_m - CAR_LEN_M
            gap_samples.append(bumper_g / np.maximum(sim.vel_arr[acc_idx_arr], 0.1))

        if collect_accs and i >= gap_warmup and i % 50 == 0:
            src = acc_idx_arr if len(acc_idx_arr) else np.arange(n, dtype=np.intp)
            acc_samples.append(sim.acc_arr[src].copy())

    if not save:
        result = {'avg_velocity': avg_vs, 'std_dev': std_devs, 'avg_accel': avg_accs, 'fuel_proxy': fuel_prx}
        if collect_gaps:
            result['gaps'] = np.concatenate(gap_samples) if gap_samples else np.array([], dtype=np.float64)
        if collect_accs:
            result['acc_samples'] = np.concatenate(acc_samples) if acc_samples else np.array([], dtype=np.float64)
        return result

    kernel = np.ones(ma_window) / ma_window
    ma_v   = np.convolve(avg_vs,   kernel, mode='full')[:steps]
    ma_s   = np.convolve(std_devs, kernel, mode='full')[:steps]

    if output_file is None:
        output_file = f"traffic_headless_{steps}steps.csv"
    with open(output_file, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'avg_velocity', 'std_dev', f'ma{ma_window}_avg_velocity', f'ma{ma_window}_std_dev'])
        for i, (v, s, mv, ms) in enumerate(zip(avg_vs, std_devs, ma_v, ma_s)):
            w.writerow([i, v, s, mv, ms])
    print(f"Saved {steps} steps → {output_file}")
    return avg_vs, std_devs
