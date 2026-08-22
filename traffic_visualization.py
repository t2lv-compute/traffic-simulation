import numpy as np
import pygame
import sys
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from traffic_model import (
    CELL_M, DT, CAR_LEN_M, IDM_V0, IDM_T, IDM_A, IDM_B, IDM_S0, IDM_DELTA,
    V_MAX, P_ACC, CAR_GAP, MA_WINDOW, ROAD_CELLS_DEFAULT, K_GAP,
    make_path, NaSchNetwork
)

# ==========================================
# Grid / display constants
# ==========================================
CELL    = 8
MARGIN  = 12
PANEL   = 160
GRAPH_H = 200

GRID_X_MIN, GRID_X_MAX = 0, 130
GRID_Y_MIN, GRID_Y_MAX = 0, 65

WIN_W = 800
WIN_H = 600

VIEW_X_MIN = float(GRID_X_MIN)
VIEW_X_MAX = float(GRID_X_MAX)
VIEW_Y_MIN = float(GRID_Y_MIN)
VIEW_Y_MAX = float(GRID_Y_MAX)

_panning    = False
_pan_last_x = 0
_pan_last_y = 0

GRAPH_UPDATE_INTERVAL = 10

_AVGV  = []
_STDEV = []
_FLOW  = []

fig = None
_ax = _ax2 = _ax3 = None
line = line_ma = line2 = line2_ma = line3 = line3_ma = None
graph_surf_cache = None


# ==========================================
# Drawing helpers
# ==========================================
def speed_color(v_ms, v0):
    if v0 <= 0:
        return (139, 0, 0)
    t = max(0.0, min(1.0, v_ms / v0))
    if t < 0.5:
        # stopped=dark red → half=bright red
        s = t / 0.5
        return (max(80, int(139 + 60 * s)), 0, 0)
    else:
        # half=bright red → fast=olive/yellow (matching reference highlight color)
        s = (t - 0.5) / 0.5
        return (int(199 - 60 * s), int(120 * s), 0)


def _recompute_cell():
    global CELL
    view_cols = max(1.0, VIEW_X_MAX - VIEW_X_MIN)
    view_rows = max(1.0, VIEW_Y_MAX - VIEW_Y_MIN)
    road_w    = WIN_W - MARGIN * 2
    road_h    = WIN_H - PANEL - GRAPH_H - MARGIN * 2
    CELL      = max(1, min(road_w / view_cols, road_h / view_rows))


def update_view(path, resize_window=False):
    global CELL, VIEW_X_MIN, VIEW_X_MAX, VIEW_Y_MIN, VIEW_Y_MAX, WIN_W, WIN_H
    xs = [p[0] for p in path]
    ys = [p[1] for p in path]
    VIEW_X_MIN = float(min(xs) - 1)
    VIEW_X_MAX = float(max(xs) + 1)
    VIEW_Y_MIN = float(min(ys) - 1)
    VIEW_Y_MAX = float(max(ys) + 1)
    view_cols  = VIEW_X_MAX - VIEW_X_MIN
    view_rows  = VIEW_Y_MAX - VIEW_Y_MIN
    if resize_window:
        info = pygame.display.Info()
        max_cell_w = (int(info.current_w * 0.92) - MARGIN * 2) / view_cols
        max_cell_h = (int(info.current_h * 0.92) - PANEL - GRAPH_H - MARGIN * 2) / view_rows
        CELL  = max(4, min(max_cell_w, max_cell_h))
        WIN_W = int(view_cols * CELL) + MARGIN * 2
        WIN_H = int(view_rows * CELL) + MARGIN * 2 + PANEL + GRAPH_H
    else:
        _recompute_cell()


def grid_to_px(gx, gy):
    px = int(MARGIN + (gx - VIEW_X_MIN) * CELL + CELL / 2)
    py = int(MARGIN + (VIEW_Y_MAX - gy) * CELL + CELL / 2)
    return px, py


def catmull_rom_px(path, fi, grid_to_px_fn):
    L  = len(path)
    lo = int(np.floor(fi)) % L
    t  = fi - np.floor(fi)
    p  = [path[(lo - 1 + i) % L] for i in range(4)]
    px = [grid_to_px_fn(*pt)[0] for pt in p]
    py = [grid_to_px_fn(*pt)[1] for pt in p]
    def cr(v, t):
        return 0.5 * ((2*v[1]) + (-v[0]+v[2])*t + (2*v[0]-5*v[1]+4*v[2]-v[3])*t*t + (-v[0]+3*v[1]-3*v[2]+v[3])*t*t*t)
    return int(cr(px, t)), int(cr(py, t))


def draw_smooth_path(surf, path, color, width, closed=False):
    pts = [grid_to_px(*p) for p in path]
    n   = len(pts)
    r   = max(1, width // 2)
    seg_end = n if closed else n - 1
    for i in range(seg_end):
        a = pts[i]
        b = pts[(i + 1) % n]
        pygame.draw.line(surf, color, a, b, width)
    joint_pts = pts if closed else pts
    for pt in joint_pts:
        pygame.draw.circle(surf, color, pt, r)


# ==========================================
# Widgets
# ==========================================
class Slider:
    def __init__(self, x, y, w, label, lo, hi, init, step=None):
        self.rect       = pygame.Rect(x, y, w, 16)
        self.label      = label
        self.lo, self.hi = lo, hi
        self.step       = step
        self.val        = init
        self.dragging   = False
        self.track_rect = pygame.Rect(x, y + 6, w, 4)

    def _val_to_x(self):
        frac = (self.val - self.lo) / (self.hi - self.lo)
        return int(self.track_rect.x + frac * self.track_rect.w)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            knob_x    = self._val_to_x()
            knob_rect = pygame.Rect(knob_x - 6, self.track_rect.y - 4, 12, 12)
            if knob_rect.collidepoint(event.pos) or self.track_rect.collidepoint(event.pos):
                self.dragging = True
                self._update_val(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update_val(event.pos[0])

    def _update_val(self, mx):
        frac = (mx - self.track_rect.x) / self.track_rect.w
        frac = max(0.0, min(1.0, frac))
        raw  = self.lo + frac * (self.hi - self.lo)
        if self.step:
            raw = round(raw / self.step) * self.step
        self.val = max(self.lo, min(self.hi, raw))

    def draw(self, surf, font):
        pygame.draw.rect(surf, (80, 80, 80), self.track_rect)
        filled = pygame.Rect(self.track_rect.x, self.track_rect.y,
                             self._val_to_x() - self.track_rect.x, 4)
        pygame.draw.rect(surf, (100, 180, 100), filled)
        kx = self._val_to_x()
        pygame.draw.circle(surf, (200, 200, 200), (kx, self.track_rect.centery), 7)
        display_val = int(self.val) if self.step and self.step >= 1 else f"{self.val:.2f}"
        text = font.render(f"{self.label}: {display_val}", True, (220, 220, 220))
        surf.blit(text, (self.track_rect.x, self.track_rect.y - 14))


class Stepper:
    def __init__(self, x, y, label, lo, hi, init, step=1):
        self.label       = label
        self.lo, self.hi = lo, hi
        self.step        = step
        self.val         = init
        self.btn_minus   = pygame.Rect(x,      y + 6, 16, 14)
        self.btn_plus    = pygame.Rect(x + 52, y + 6, 16, 14)
        self.label_x     = x
        self.label_y     = y - 8

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.btn_minus.collidepoint(event.pos):
                self.val = max(self.lo, self.val - self.step)
            elif self.btn_plus.collidepoint(event.pos):
                self.val = min(self.hi, self.val + self.step)

    def draw(self, surf, font):
        display_val = int(self.val) if self.step >= 1 else f"{self.val:.2f}"
        surf.blit(font.render(f"{self.label}: {display_val}", True, (220, 220, 220)),
                  (self.label_x, self.label_y))
        for btn, lbl in ((self.btn_minus, "-"), (self.btn_plus, "+")):
            hover = btn.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(surf, (100, 100, 100) if hover else (60, 60, 60), btn, border_radius=3)
            pygame.draw.rect(surf, (120, 120, 120), btn, 1, border_radius=3)
            t = font.render(lbl, True, (230, 230, 230))
            surf.blit(t, t.get_rect(center=btn.center))
        val_t = font.render(str(int(self.val)), True, (220, 220, 220))
        surf.blit(val_t, val_t.get_rect(center=(self.btn_minus.right + 18, self.btn_minus.centery)))


class CycleButton:
    def __init__(self, x, y, w, h, label, options, color=(60, 60, 90)):
        self.rect        = pygame.Rect(x, y, w, h)
        self.label       = label
        self.options     = options
        self.idx         = 0
        self.color       = color
        self.hover_color = tuple(min(c + 40, 255) for c in color)
        self.clicked     = False

    @property
    def val(self):
        return self.options[self.idx]

    def handle_event(self, event):
        self.clicked = False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.idx = (self.idx + 1) % len(self.options)
                self.clicked = True

    def draw(self, surf, font):
        color = self.hover_color if self.rect.collidepoint(pygame.mouse.get_pos()) else self.color
        pygame.draw.rect(surf, color, self.rect, border_radius=4)
        pygame.draw.rect(surf, (120, 120, 120), self.rect, 1, border_radius=4)
        text = font.render(f"{self.label}: {self.val}", True, (230, 230, 230))
        surf.blit(text, text.get_rect(center=self.rect.center))


class Button:
    def __init__(self, x, y, w, h, label, color=(60, 60, 60)):
        self.rect        = pygame.Rect(x, y, w, h)
        self.label       = label
        self.color       = color
        self.hover_color = tuple(min(c + 40, 255) for c in color)
        self.clicked     = False

    def handle_event(self, event):
        self.clicked = False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.clicked = True

    def draw(self, surf, font):
        color = self.hover_color if self.rect.collidepoint(pygame.mouse.get_pos()) else self.color
        pygame.draw.rect(surf, color, self.rect, border_radius=4)
        pygame.draw.rect(surf, (120, 120, 120), self.rect, 1, border_radius=4)
        text = font.render(self.label, True, (230, 230, 230))
        surf.blit(text, text.get_rect(center=self.rect.center))



# ==========================================
# Main pygame loop
# ==========================================
def main():
    global _AVGV, _STDEV, _FLOW, line_ma, line2_ma, CELL, WIN_W, WIN_H, graph_surf_cache
    global VIEW_X_MIN, VIEW_X_MAX, VIEW_Y_MIN, VIEW_Y_MAX, _panning, _pan_last_x, _pan_last_y
    global PANEL, GRAPH_H
    pygame.init()
    update_view(make_path(ROAD_CELLS_DEFAULT), resize_window=True)
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("IDM Traffic Simulation")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("consolas", 11)
    font_b = pygame.font.SysFont("consolas", 12, bold=True)

    global fig, _ax, _ax2, _ax3, line, line_ma, line2, line2_ma, line3, line3_ma, graph_surf_cache
    _DPI = 100
    fig, _ax = plt.subplots(figsize=(WIN_W / _DPI, GRAPH_H / _DPI), dpi=_DPI)
    fig.patch.set_facecolor('#141414')
    _ax.set_facecolor('#1a1a1a')
    _ax2 = _ax.twinx()
    _ax3 = _ax.twinx()
    _ax3.spines['right'].set_position(('axes', 1.08))
    line,     = _ax.plot([], [], color='#4db8ff', alpha=0.35, label='Avg Velocity')
    line_ma,  = _ax.plot([], [], color='#4db8ff', linewidth=2, label=f'Avg Velocity (MA{MA_WINDOW})')
    line2,    = _ax2.plot([], [], 'r-', alpha=0.35, label='Std Dev')
    line2_ma, = _ax2.plot([], [], 'r-', linewidth=2, label=f'Std Dev (MA{MA_WINDOW})')
    line3,    = _ax3.plot([], [], color='#b07cff', alpha=0.35, label='Flow')
    line3_ma, = _ax3.plot([], [], color='#b07cff', linewidth=2, label=f'Flow (MA{MA_WINDOW})')
    _ax.set_xlabel('Step #', color='#aaaaaa')
    _ax.set_ylabel('Avg Velocity (m/s)', color='#4db8ff')
    _ax2.set_ylabel('Std Dev (m/s)', color='#ff6666')
    _ax3.set_ylabel('Flow', color='#b07cff')
    _ax.tick_params(colors='#aaaaaa')
    _ax2.tick_params(colors='#aaaaaa')
    _ax3.tick_params(colors='#aaaaaa')
    for spine in list(_ax.spines.values()) + list(_ax2.spines.values()) + list(_ax3.spines.values()):
        spine.set_edgecolor('#444444')
    h1, l1 = _ax.get_legend_handles_labels()
    h2, l2 = _ax2.get_legend_handles_labels()
    h3, l3 = _ax3.get_legend_handles_labels()
    _ax.legend(h1 + h2 + h3, l1 + l2 + l3, loc='upper left',
               facecolor='#222222', edgecolor='#444444', labelcolor='#cccccc', fontsize=8)
    fig.tight_layout(pad=0.5)

    def label(surf, text, gx, gy, color=(160, 160, 160)):
        px, py = grid_to_px(gx, gy)
        t = font.render(text, True, color)
        surf.blit(t, t.get_rect(center=(px, py)))

    def build_road_surf(path):
        surf = pygame.Surface((WIN_W, WIN_H - PANEL - GRAPH_H))
        surf.fill((255, 255, 255))
        car_px  = max(6, int(CELL * CAR_LEN_M / CELL_M))
        car_h   = max(4, int(car_px * 0.65))
        road_w  = car_h + 12
        fill_w  = car_h + 8
        draw_smooth_path(surf, path, (55, 55, 55), road_w, closed=True)
        draw_smooth_path(surf, path, (72, 72, 72), fill_w, closed=True)
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        cx = (min(xs) + max(xs)) // 2
        label(surf, "MAIN ROAD (BOTTOM)", cx, min(ys) - 2, color=(160, 160, 160))
        label(surf, "MAIN ROAD (TOP)",    cx, max(ys) + 2, color=(160, 160, 160))
        return surf

    BAR_H            = 6
    _resize_which    = None   # None | 'panel_top' | 'graph_top'
    _resize_start_my      = 0
    _resize_start_PANEL   = PANEL
    _resize_start_GRAPH_H = GRAPH_H

    col1_x = 20
    col2_x = WIN_W // 2 - 60
    col3_x = WIN_W - 220

    s_vmax = s_road = s_cars = s_speed = s_acc = s_timegap = s_center_k = s_spawn_offset = None
    btn_mode = btn_pause = btn_reset = btn_resetview = None
    sliders = steppers = buttons = []

    def build_widgets():
        nonlocal s_vmax, s_road, s_cars, s_speed, s_acc, s_timegap, s_center_k, s_spawn_offset
        nonlocal btn_mode, btn_pause, btn_reset, btn_resetview
        nonlocal sliders, steppers, buttons

        v_vmax   = s_vmax.val         if s_vmax         else IDM_V0
        v_road   = s_road.val         if s_road         else ROAD_CELLS_DEFAULT
        v_cars   = s_cars.val         if s_cars         else CAR_GAP
        v_speed  = s_speed.val        if s_speed        else 1
        v_acc    = s_acc.val          if s_acc          else P_ACC
        v_tg     = s_timegap.val      if s_timegap      else 2
        v_ck     = s_center_k.val     if s_center_k     else K_GAP
        v_offset = s_spawn_offset.val if s_spawn_offset else 0.0
        m_idx    = btn_mode.idx       if btn_mode       else 0

        py   = WIN_H - PANEL - GRAPH_H
        row1 = py + 22; row2 = py + 58; row3 = py + 94; row4 = py + 130

        s_vmax        = Slider(col1_x, row1, 160, "V0 (m/s)",      10,  40,  v_vmax,   step=1)
        s_spawn_offset = Slider(col1_x, row2, 160, "Spawn Offset", 0.0, 1.0, v_offset)
        s_road        = Slider(col1_x, row3, 160, "Road Cells",     8,  360, v_road,   step=2)
        s_cars        = Stepper(col2_x, row1, "Car Gap",    0,  50, v_cars,  step=1)
        s_speed       = Slider(col2_x, row2, 160, "Sim Speed", -20, 20,  v_speed, step=1)
        s_acc         = Slider(col2_x, row3, 160, "ACC %",    0.0, 1.0, v_acc)
        s_timegap     = Stepper(col2_x, row4, "Timegap T",   1,  10, v_tg,    step=1)
        s_center_k    = Stepper(col3_x, row4, "Center k", 0.05, 2.0, v_ck,   step=0.05)

        btn_mode      = CycleButton(col1_x, row4, 160, 22, "Mode",
                                    ["default", "timegap", "center"])
        btn_mode.idx  = m_idx
        btn_pause     = Button(col3_x, row1, 120, 26, "Play / Pause", (40, 90, 40))
        btn_reset     = Button(col3_x, row2, 120, 26, "Reset",        (90, 40, 40))
        btn_resetview = Button(col3_x, row3, 120, 26, "Reset View",   (40, 60, 100))

        sliders  = [s_vmax, s_spawn_offset, s_speed, s_acc, s_road]
        steppers = [s_cars, s_timegap, s_center_k]
        buttons  = [btn_pause, btn_reset, btn_resetview]

    build_widgets()

    def current_mode():
        m = btn_mode.val
        if m == "timegap":
            return f"timegap {int(s_timegap.val)}"
        if m == "center":
            return f"center {s_center_k.val:.2f}"
        return m

    def make_sim(reset_view=False):
        path = make_path(int(s_road.val))
        if reset_view:
            update_view(path)
        sim = NaSchNetwork(path, s_vmax.val, int(s_cars.val), s_acc.val,
                           mode=current_mode(), spawn_offset=s_spawn_offset.val)
        return sim, path

    sim, cur_path   = make_sim(reset_view=True)
    road_surf       = build_road_surf(cur_path)
    is_paused       = True
    frame_count     = 0
    step_count      = 0
    last_graph_step = -1
    prev_settings   = (s_vmax.val, int(s_cars.val), s_acc.val, int(s_road.val), current_mode(), s_spawn_offset.val)
    interp_t        = 1.0
    frames_per_step = 1
    selected_car    = None
    _car_surf_cache = {}
    _drag_started   = False
    _drag_dist      = 0

    def car_px_current(car):
        return catmull_rom_px(cur_path, car.arc_to_float_idx(), grid_to_px)

    while True:
        panel_y = WIN_H - PANEL - GRAPH_H
        graph_y = WIN_H - GRAPH_H
        bar1_y  = panel_y
        bar2_y  = graph_y

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                is_paused = not is_paused
                if not is_paused:
                    selected_car = None

            if event.type == pygame.KEYDOWN and is_paused and selected_car is not None:
                if event.key == pygame.K_UP:
                    selected_car.vel = min(selected_car.vel + 1.0, selected_car.v0)
                elif event.key == pygame.K_DOWN:
                    selected_car.vel = max(selected_car.vel - 1.0, 0.0)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if abs(my - bar1_y) <= BAR_H:
                    _resize_which         = 'panel_top'
                    _resize_start_my      = my
                    _resize_start_PANEL   = PANEL
                    _resize_start_GRAPH_H = GRAPH_H
                elif abs(my - bar2_y) <= BAR_H:
                    _resize_which         = 'graph_top'
                    _resize_start_my      = my
                    _resize_start_PANEL   = PANEL
                    _resize_start_GRAPH_H = GRAPH_H
                elif my < bar1_y:
                    _panning      = False
                    _pan_last_x, _pan_last_y = mx, my
                    _drag_started = True
                    _drag_dist    = 0

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                mx, my = event.pos
                if _resize_which:
                    _resize_which = None
                elif _drag_dist < 6 and is_paused and my < bar1_y and not _panning:
                    best, best_dist = None, CELL * 2
                    for car in sim.cars:
                        px, py = car_px_current(car)
                        d = abs(px - mx) + abs(py - my)
                        if d < best_dist:
                            best_dist, best = d, car
                    selected_car = best
                _panning      = False
                _drag_started = False
                _drag_dist    = 0

            if event.type == pygame.MOUSEMOTION:
                mx, my = event.pos
                if _resize_which:
                    dy = my - _resize_start_my
                    if _resize_which == 'panel_top':
                        PANEL = max(60, min(WIN_H - GRAPH_H - 100, _resize_start_PANEL - dy))
                        build_widgets()
                        road_surf = build_road_surf(cur_path)
                    else:
                        GRAPH_H = max(60, min(WIN_H - PANEL - 100, _resize_start_GRAPH_H + dy))
                        fig.set_size_inches(WIN_W / _DPI, GRAPH_H / _DPI)
                        graph_surf_cache = None
                        build_widgets()
                elif _drag_started and my < bar1_y:
                    dx = mx - _pan_last_x
                    dy = my - _pan_last_y
                    _drag_dist += abs(dx) + abs(dy)
                    if _drag_dist >= 6:
                        _panning = True
                    if _panning:
                        dgx = -dx / CELL
                        dgy =  dy / CELL
                        VIEW_X_MIN += dgx; VIEW_X_MAX += dgx
                        VIEW_Y_MIN += dgy; VIEW_Y_MAX += dgy
                        road_surf = build_road_surf(cur_path)
                    _pan_last_x, _pan_last_y = mx, my

            # zoom: scroll wheel (only over road area)
            if event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if my < bar1_y:
                    scale = 0.88 if event.y > 0 else 1.0 / 0.88
                    mgx = VIEW_X_MIN + (mx - MARGIN) / CELL
                    mgy = VIEW_Y_MAX - (my - MARGIN) / CELL
                    VIEW_X_MIN = mgx + (VIEW_X_MIN - mgx) * scale
                    VIEW_X_MAX = mgx + (VIEW_X_MAX - mgx) * scale
                    VIEW_Y_MIN = mgy + (VIEW_Y_MIN - mgy) * scale
                    VIEW_Y_MAX = mgy + (VIEW_Y_MAX - mgy) * scale
                    _recompute_cell()
                    road_surf = build_road_surf(cur_path)
                    _car_surf_cache.clear()

            if _resize_which is None:
                for s in sliders:
                    s.handle_event(event)
                for s in steppers:
                    s.handle_event(event)
                for b in buttons:
                    b.handle_event(event)
                btn_mode.handle_event(event)

            if btn_pause.clicked:
                is_paused = not is_paused
                if not is_paused:
                    selected_car = None
            if btn_resetview.clicked:
                update_view(cur_path)
                road_surf = build_road_surf(cur_path)
                _car_surf_cache.clear()
            if btn_reset.clicked:
                sim, cur_path   = make_sim()
                road_surf       = build_road_surf(cur_path)
                is_paused       = True
                frame_count     = step_count = 0
                last_graph_step = -1
                interp_t        = 1.0
                selected_car    = None
                prev_settings   = (s_vmax.val, int(s_cars.val), s_acc.val, int(s_road.val), current_mode(), s_spawn_offset.val)
                _AVGV = []; _STDEV = []; _FLOW = []
                graph_surf_cache = None
                _car_surf_cache.clear()
                for l in (line, line_ma, line2, line2_ma, line3, line3_ma):
                    l.set_xdata([]); l.set_ydata([])

        cur_settings = (s_vmax.val, int(s_cars.val), s_acc.val, int(s_road.val), current_mode(), s_spawn_offset.val)
        if cur_settings != prev_settings:
            sim, cur_path   = make_sim()
            road_surf       = build_road_surf(cur_path)
            frame_count     = step_count = 0
            last_graph_step = -1
            interp_t        = 1.0
            prev_settings   = cur_settings
            _AVGV = []; _STDEV = []; _FLOW = []
            graph_surf_cache = None
            _car_surf_cache.clear()

        if not is_paused:
            speed = int(s_speed.val)
            density = len(sim.cars) / len(cur_path)
            if speed > 0:
                for _ in range(max(1, speed)):
                    for car in sim.cars:
                        car.snapshot()
                    sim.step()
                    step_count += 1
                    vels_ = sim.vel_arr
                    _AVGV.append(float(vels_.mean()))
                    _STDEV.append(float(vels_.std()))
                    _FLOW.append(density * float(vels_.mean()))
                frames_per_step = 1
                interp_t        = 1.0
            else:
                frames_per_step = 2 + abs(speed)
                if frame_count % frames_per_step == 0:
                    for car in sim.cars:
                        car.snapshot()
                    sim.step()
                    step_count += 1
                    vels_ = sim.vel_arr
                    _AVGV.append(float(vels_.mean()))
                    _STDEV.append(float(vels_.std()))
                    _FLOW.append(density * float(vels_.mean()))
                    interp_t = 0.0
                else:
                    interp_t = min(1.0, interp_t + 1.0 / frames_per_step)
            frame_count += 1

        screen.blit(road_surf, (0, 0))

        def make_car_surf(size, color, is_acc):
            # Landscape surface (w=along-road, h=across-road); front = right edge.
            w = size
            h = max(4, int(size * 0.65))
            surf = pygame.Surface((w, h), pygame.SRCALPHA)
            s = size / 100
            br = max(1, int(3 * s))
            # Body
            pad = max(1, int(3 * s))
            body = pygame.Rect(pad, pad, w - 2*pad, h - 2*pad)
            pygame.draw.rect(surf, color, body, border_radius=br)
            outline = (255, 255, 255) if is_acc else (10, 10, 10)
            pygame.draw.rect(surf, outline, body, max(1, int(2.5*s)), border_radius=br)
            # Two portrait windows side by side
            win_w  = max(2, int(w * 0.20))
            win_h  = max(3, int(h * 0.50))
            win_y  = (h - win_h) // 2
            win1_x = max(pad+2, int(w * 0.18))
            win2_x = max(win1_x + win_w + 2, int(w * 0.52))
            win_color = (170, 210, 255)
            win_br = max(1, int(1.5*s))
            for wx in (win1_x, win2_x):
                pygame.draw.rect(surf, win_color, (wx, win_y, win_w, win_h), border_radius=win_br)
                pygame.draw.rect(surf, (10,10,10), (wx, win_y, win_w, win_h), 1, border_radius=win_br)
            # Yellow corner lights
            lc = (255, 220, 0)
            lw = max(2, int(5*s)); lh = max(2, int(8*s))
            for ly_pos in (int(8*s), h - int(8*s) - lh):
                pygame.draw.rect(surf, lc, (w - pad - lw, ly_pos, lw, lh))
                pygame.draw.rect(surf, lc, (pad,          ly_pos, lw, lh))
            # rear bumper stub (left edge)
            bp_w = max(2, int(5*s)); bp_h = max(1, int(4*s))
            pygame.draw.rect(surf, (30,30,30), (0, h//2 - bp_h//2, bp_w, bp_h))
            return surf

        L = len(cur_path)
        for car in sim.cars:
            fi_curr  = car.arc_to_float_idx()
            fi_prev  = (car.prev_pos / CELL_M) % L
            delta    = fi_curr - fi_prev
            if delta > L / 2:    delta -= L
            elif delta < -L / 2: delta += L
            fi_interp = (fi_prev + interp_t * delta) % L
            px, py    = catmull_rom_px(cur_path, fi_interp, grid_to_px)

            color = (0, 175, 155) if car.is_acc else (30, 120, 220)
            # centered-difference tangent: direction from 0.5-cells behind to 0.5-cells ahead
            fi_b = fi_interp - 0.75
            fi_f = fi_interp + 0.75
            lo_b = int(np.floor(fi_b)) % L;  fr_b = fi_b - np.floor(fi_b)
            lo_f = int(np.floor(fi_f)) % L;  fr_f = fi_f - np.floor(fi_f)
            bx = cur_path[lo_b][0] * (1 - fr_b) + cur_path[(lo_b + 1) % L][0] * fr_b
            by = cur_path[lo_b][1] * (1 - fr_b) + cur_path[(lo_b + 1) % L][1] * fr_b
            fx = cur_path[lo_f][0] * (1 - fr_f) + cur_path[(lo_f + 1) % L][0] * fr_f
            fy = cur_path[lo_f][1] * (1 - fr_f) + cur_path[(lo_f + 1) % L][1] * fr_f
            angle = float(np.degrees(np.arctan2(fy - by, fx - bx)))

            size      = max(4, int(CELL * CAR_LEN_M / CELL_M))
            cache_key = (size, color, car.is_acc)
            if cache_key not in _car_surf_cache:
                ch = max(3, int(size * 0.65))
                if size < 10:
                    s = pygame.Surface((size, ch), pygame.SRCALPHA)
                    pygame.draw.rect(s, color, (0, 0, size, ch))
                    if car.is_acc:
                        pygame.draw.rect(s, (255, 255, 255), (0, 0, size, ch), 1)
                    _car_surf_cache[cache_key] = s
                else:
                    _car_surf_cache[cache_key] = make_car_surf(size, color, car.is_acc)
            car_surf = _car_surf_cache[cache_key]
            rotated = pygame.transform.rotate(car_surf, angle)
            screen.blit(rotated, rotated.get_rect(center=(px, py)))
            if car is selected_car:
                hw = size // 2 + 2
                hh = max(3, int(size * 0.65)) // 2 + 2
                pygame.draw.rect(screen, (255, 255, 0), (px - hw, py - hh, hw*2, hh*2), 2)

        pygame.draw.rect(screen, (20, 20, 20), (0, panel_y, WIN_W, PANEL))
        for s in sliders:
            s.draw(screen, font)
        for s in steppers:
            s.draw(screen, font)
        for b in buttons:
            b.draw(screen, font_b)
        btn_mode.draw(screen, font)

        vels         = sim.vel_arr if sim.cars else np.zeros(1)
        avg_v        = float(vels.mean())
        st_dev       = float(vels.std())
        status_color = (80, 200, 80) if not is_paused else (200, 80, 80)
        status_text  = "RUNNING" if not is_paused else "PAUSED  [SPACE]"

        if not is_paused and frame_count % GRAPH_UPDATE_INTERVAL == 0 and _AVGV:
            arr_v  = np.array(_AVGV);  arr_s = np.array(_STDEV);  arr_f = np.array(_FLOW)
            xs     = np.arange(len(arr_v))
            kernel = np.ones(MA_WINDOW) / MA_WINDOW
            ma_v   = np.convolve(arr_v, kernel, mode='full')[:len(arr_v)]
            ma_s   = np.convolve(arr_s, kernel, mode='full')[:len(arr_s)]
            ma_f   = np.convolve(arr_f, kernel, mode='full')[:len(arr_f)]
            line.set_xdata(xs);     line.set_ydata(arr_v)
            line2.set_xdata(xs);    line2.set_ydata(arr_s)
            line3.set_xdata(xs);    line3.set_ydata(arr_f)
            line_ma.set_xdata(xs);  line_ma.set_ydata(ma_v)
            line2_ma.set_xdata(xs); line2_ma.set_ydata(ma_s)
            line3_ma.set_xdata(xs); line3_ma.set_ydata(ma_f)
            _ax.relim();  _ax.autoscale_view()
            _ax2.relim(); _ax2.autoscale_view()
            _ax3.relim(); _ax3.autoscale_view()
            fig.canvas.draw()
            buf       = fig.canvas.buffer_rgba()
            gw, gh    = fig.canvas.get_width_height()
            graph_arr = np.frombuffer(buf, dtype=np.uint8).reshape(gh, gw, 4)
            graph_surf_cache = pygame.surfarray.make_surface(
                graph_arr[:, :, :3].swapaxes(0, 1))

        sel_info = f"   selected v={selected_car.vel:.1f} m/s (↑↓)" if selected_car else ""
        t = font_b.render(
            f"{status_text}   step {step_count}   cars {len(sim.cars)}   avg v {avg_v:.2f} m/s   std {st_dev:.2f}{sel_info}",
            True, status_color)
        screen.blit(t, (col1_x, panel_y - 16))

        lx = col3_x
        ly = panel_y + 6
        steps_bar = 12
        for k in range(steps_bar):
            c = speed_color(sim.v0 * k / (steps_bar - 1), sim.v0)
            pygame.draw.rect(screen, c, (lx + k * 14, ly, 12, 8))
        screen.blit(font.render("0", True, (150, 150, 150)), (lx - 12, ly))
        screen.blit(font.render(f"{sim.v0:.0f}", True, (150, 150, 150)),
                    (lx + steps_bar * 14 + 2, ly))

        pygame.draw.rect(screen, (20, 20, 20), (0, graph_y, WIN_W, GRAPH_H))
        if graph_surf_cache is not None:
            screen.blit(graph_surf_cache, (0, graph_y))
        else:
            no_data = font.render("Graph will appear once simulation runs", True, (80, 80, 80))
            screen.blit(no_data, no_data.get_rect(center=(WIN_W // 2, graph_y + GRAPH_H // 2)))

        # resize bars
        mx_cur, my_cur = pygame.mouse.get_pos()
        for by_bar in (bar1_y, bar2_y):
            near  = abs(my_cur - by_bar) <= BAR_H or _resize_which is not None
            bcol  = (110, 110, 160) if near else (50, 50, 70)
            pygame.draw.rect(screen, bcol, (0, by_bar - BAR_H // 2, WIN_W, BAR_H))
            for gx in range(WIN_W // 2 - 40, WIN_W // 2 + 40, 6):
                pygame.draw.circle(screen, (160, 160, 200), (gx, by_bar), 1)

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
