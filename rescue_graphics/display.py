from __future__ import annotations
import math
import os
import time
import warnings

from rescue_core.actions import ARROWS
from rescue_core.location import GridLocation
from rescue_core.rescue_grid import TERMINAL_STATE


TILE = 48
LARGE_TILE = 32
PADDING = 24
HUD = 170
MIN_WIDTH = 900
_ACTIVE_MDP = None
_TILE_DETAIL_CACHE = {}

COLORS = {
    "bg": (17, 24, 32),
    "panel": (24, 34, 45),
    "grid": (53, 67, 83),
    "wall": (43, 48, 55),
    "wall_edge": (31, 37, 45),
    "clear": (224, 232, 238),
    "clear_alt": (216, 226, 233),
    "base": (78, 172, 120),
    "base_light": (177, 247, 207),
    "rubble": (168, 160, 137),
    "rubble_dark": (78, 73, 63),
    "rubble_light": (211, 202, 174),
    "sand": (226, 185, 102),
    "sand_dark": (58, 41, 26),
    "sand_light": (255, 218, 147),
    "sand_mid": (241, 199, 111),
    "sand_shadow": (117, 80, 39),
    "water": (78, 147, 194),
    "water_light": (155, 210, 236),
    "smoke": (131, 141, 151),
    "charge": (77, 180, 126),
    "charge_light": (177, 247, 207),
    "robot_yellow": (247, 190, 56),
    "robot_yellow_dark": (195, 134, 32),
    "robot_body": (244, 202, 97),
    "robot_panel": (210, 143, 48),
    "robot_tread": (44, 48, 53),
    "robot_tread_light": (91, 96, 103),
    "robot_eye": (245, 249, 255),
    "robot_pupil": (28, 38, 50),
    "robot_glint": (255, 255, 255),
    "collapse": (199, 72, 91),
    "survivor": (255, 211, 106),
    "survivor_done": (92, 174, 113),
    "survivor_clothes": (89, 149, 223),
    "route": (61, 169, 255),
    "route_dark": (26, 112, 187),
    "learned_route": (255, 197, 65),
    "learned_route_dark": (169, 115, 24),
    "text": (240, 243, 247),
    "muted": (179, 188, 198),
}


def _pygame():
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated.*")
    import pygame
    return pygame


def _tile(mdp=None):
    mdp = mdp or _ACTIVE_MDP
    if mdp is not None and mdp.grid.height > 10:
        return LARGE_TILE
    return TILE


def _window(mdp):
    tile = _tile(mdp)
    grid_width = PADDING * 2 + mdp.grid.width * tile
    return max(MIN_WIDTH, grid_width), PADDING * 2 + mdp.grid.height * tile + HUD


def _grid_left(mdp=None):
    mdp = mdp or _ACTIVE_MDP
    if mdp is None:
        return PADDING
    tile = _tile(mdp)
    width, _ = _window(mdp)
    return max(PADDING, (width - mdp.grid.width * tile) // 2)


def _rect(loc, mdp=None):
    tile = _tile(mdp)
    return _grid_left(mdp) + loc.col * tile, PADDING + loc.row * tile, tile, tile


def _center(loc, mdp=None):
    x, y, w, h = _rect(loc, mdp)
    return x + w // 2, y + h // 2


def _is_stale_terrain(mdp):
    return mdp.__class__.__name__ == "StaleTerrainRescueGridMDP"


def _tile_color(ch, row=0, col=0):
    if ch == "#":
        return COLORS["wall"]
    if ch == "B":
        return COLORS["base_light"]
    if ch == "S":
        return (231, 238, 245)
    if ch == "X":
        return (255, 226, 233)
    if ch == "r":
        return COLORS["rubble"]
    if ch == "m":
        return COLORS["sand"]
    if ch == "w":
        return COLORS["water"]
    if ch == "g":
        return COLORS["smoke"]
    return COLORS["clear"] if (row + col) % 2 == 0 else COLORS["clear_alt"]


def _draw_tile_details(pygame, surface, ch, rect):
    x, y, w, h = rect
    if w != TILE or h != TILE:
        cache_key = (ch, w, h)
        scaled = _TILE_DETAIL_CACHE.get(cache_key)
        if scaled is None:
            temp = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
            _draw_tile_details(pygame, temp, ch, pygame.Rect(0, 0, TILE, TILE))
            scaled = pygame.transform.smoothscale(temp, (w, h))
            _TILE_DETAIL_CACHE[cache_key] = scaled
        surface.blit(scaled, (x, y))
        return
    if ch == "#":
        pygame.draw.rect(surface, COLORS["wall_edge"], rect, 2, border_radius=4)
        pygame.draw.line(surface, (58, 66, 76), (x + 8, y + 12), (x + w - 10, y + 12), 2)
        pygame.draw.line(surface, (32, 37, 44), (x + 10, y + h - 10), (x + w - 8, y + h - 10), 2)
    elif ch == "B":
        pygame.draw.circle(surface, (230, 255, 236), (x + w // 2, y + h // 2), 18)
        pygame.draw.circle(surface, COLORS["base"], (x + w // 2, y + h // 2), 17, 3)
        pygame.draw.line(surface, COLORS["base"], (x + 17, y + 24), (x + 31, y + 24), 5)
        pygame.draw.line(surface, COLORS["base"], (x + 24, y + 17), (x + 24, y + 31), 5)
    elif ch == "X":
        cx, cy = x + w // 2, y + h // 2
        pygame.draw.circle(surface, (255, 226, 233), (cx, cy), 21)
        slab = [(x + 7, y + 34), (x + 15, y + 22), (x + 28, y + 18), (x + 42, y + 28), (x + 39, y + 42), (x + 13, y + 42)]
        pygame.draw.polygon(surface, COLORS["rubble_dark"], [(px + 2, py + 2) for px, py in slab])
        pygame.draw.polygon(surface, COLORS["rubble_light"], slab)
        pygame.draw.polygon(surface, COLORS["rubble_dark"], slab, 2)
        pygame.draw.line(surface, COLORS["collapse"], (x + 25, y + 19), (x + 20, y + 29), 3)
        pygame.draw.line(surface, COLORS["collapse"], (x + 20, y + 29), (x + 29, y + 34), 3)
        pygame.draw.line(surface, COLORS["collapse"], (x + 29, y + 34), (x + 25, y + 42), 3)
        pygame.draw.polygon(surface, COLORS["collapse"], [(cx + 12, cy - 18), (cx + 1, cy + 2), (cx + 23, cy + 2)])
        pygame.draw.line(surface, (255, 244, 190), (cx + 12, cy - 11), (cx + 12, cy - 3), 2)
        pygame.draw.circle(surface, (255, 244, 190), (cx + 12, cy), 2)
    elif ch == "r":
        pygame.draw.ellipse(surface, COLORS["rubble_dark"], (x + 6, y + 36, 37, 7))
        stones = [
            ([(x + 8, y + 35), (x + 13, y + 22), (x + 22, y + 20), (x + 27, y + 36), (x + 16, y + 41)], COLORS["rubble_light"]),
            ([(x + 23, y + 36), (x + 31, y + 23), (x + 42, y + 26), (x + 39, y + 41), (x + 27, y + 41)], COLORS["rubble"]),
            ([(x + 16, y + 24), (x + 24, y + 10), (x + 35, y + 16), (x + 31, y + 30), (x + 20, y + 31)], COLORS["rubble_light"]),
            ([(x + 27, y + 23), (x + 37, y + 13), (x + 44, y + 22), (x + 38, y + 32), (x + 29, y + 30)], COLORS["rubble"]),
            ([(x + 11, y + 40), (x + 22, y + 34), (x + 31, y + 40), (x + 24, y + 45), (x + 12, y + 45)], (141, 132, 109)),
        ]
        for points, color in stones:
            pygame.draw.polygon(surface, COLORS["rubble_dark"], [(px + 2, py + 2) for px, py in points])
            pygame.draw.polygon(surface, color, points)
            pygame.draw.polygon(surface, COLORS["rubble_dark"], points, 2)
        crack_color = (104, 96, 82)
        pygame.draw.line(surface, crack_color, (x + 17, y + 25), (x + 22, y + 32), 2)
        pygame.draw.line(surface, crack_color, (x + 25, y + 14), (x + 31, y + 21), 2)
        pygame.draw.line(surface, crack_color, (x + 31, y + 27), (x + 38, y + 29), 2)
        pygame.draw.line(surface, crack_color, (x + 17, y + 39), (x + 23, y + 36), 2)
    elif ch == "m":
        pygame.draw.ellipse(surface, COLORS["sand_shadow"], (x + 5, y + 39, 38, 6))
        rear_dune = [
            (x + 9, y + 31), (x + 15, y + 22), (x + 20, y + 21),
            (x + 25, y + 27), (x + 30, y + 25), (x + 36, y + 15),
            (x + 43, y + 18), (x + 46, y + 31), (x + 46, y + 42),
            (x + 9, y + 42),
        ]
        front_dune = [
            (x + 2, y + 39), (x + 10, y + 31), (x + 18, y + 29),
            (x + 27, y + 35), (x + 35, y + 28), (x + 46, y + 37),
            (x + 46, y + 44), (x + 2, y + 44),
        ]
        pygame.draw.polygon(surface, COLORS["sand_mid"], rear_dune)
        pygame.draw.lines(surface, COLORS["sand_dark"], False, rear_dune[:8], 3)
        pygame.draw.polygon(surface, COLORS["sand_light"], [(x + 16, y + 39), (x + 25, y + 28), (x + 35, y + 39)])
        pygame.draw.polygon(surface, COLORS["sand_mid"], front_dune)
        pygame.draw.lines(surface, COLORS["sand_dark"], False, front_dune[:6], 3)
        pygame.draw.line(surface, COLORS["sand_dark"], (x + 11, y + 38), (x + 22, y + 34), 2)
        pygame.draw.line(surface, COLORS["sand_dark"], (x + 29, y + 37), (x + 40, y + 35), 2)
        for px, py, radius in [(9, 38, 2), (18, 34, 2), (28, 31, 2), (39, 37, 2)]:
            pygame.draw.circle(surface, COLORS["sand_dark"], (x + px, y + py), radius)
    elif ch == "w":
        for i in range(3):
            yy = y + 16 + i * 8
            pygame.draw.arc(surface, COLORS["water_light"], (x + 8, yy, 16, 8), 0, math.pi, 2)
            pygame.draw.arc(surface, COLORS["water_light"], (x + 23, yy, 16, 8), 0, math.pi, 2)
    elif ch == "g":
        for i in range(3):
            yy = y + 14 + i * 8
            pygame.draw.arc(surface, (214, 221, 226), (x + 8 + i * 4, yy, 26, 10), 0, math.pi, 2)


def _draw_route_marker(pygame, surface, loc, prev_loc=None, next_loc=None):
    x, y, w, h = _rect(loc)
    cx, cy = x + w // 2, y + h // 2
    s = w / TILE
    sc = lambda value: max(1, int(round(value * s)))
    if prev_loc and next_loc:
        dr = next_loc.row - prev_loc.row
        dc = next_loc.col - prev_loc.col
    elif next_loc:
        dr = next_loc.row - loc.row
        dc = next_loc.col - loc.col
    elif prev_loc:
        dr = loc.row - prev_loc.row
        dc = loc.col - prev_loc.col
    else:
        dr, dc = 0, 1
    if dr == 0 and dc == 0:
        return
    if abs(dc) >= abs(dr):
        pts = [(cx + sc(9), cy), (cx - sc(5), cy - sc(7)), (cx - sc(5), cy + sc(7))] if dc >= 0 else [(cx - sc(9), cy), (cx + sc(5), cy - sc(7)), (cx + sc(5), cy + sc(7))]
    else:
        pts = [(cx, cy + sc(9)), (cx - sc(7), cy - sc(5)), (cx + sc(7), cy - sc(5))] if dr >= 0 else [(cx, cy - sc(9)), (cx - sc(7), cy + sc(5)), (cx + sc(7), cy + sc(5))]
    radius = sc(10)
    pygame.draw.circle(surface, (218, 239, 255), (cx, cy), radius)
    pygame.draw.polygon(surface, COLORS["route"], pts)
    pygame.draw.circle(surface, COLORS["route_dark"], (cx, cy), radius, 1)


def _draw_route_line(pygame, surface, mdp, path, color, dark_color, lane_offset=0):
    cells = [state for state in path if state != TERMINAL_STATE]
    if len(cells) < 2:
        return
    raw_centers = []
    for loc in cells:
        x, y, w, h = _rect(loc, mdp)
        raw_centers.append((x + w // 2, y + h // 2))
    line_width = max(3, _tile(mdp) // 8)
    core_width = max(2, line_width // 2)
    dot_radius = max(3, _tile(mdp) // 9)
    shifted_points = []
    for index, (cx, cy) in enumerate(raw_centers):
        if index + 1 < len(raw_centers):
            nx, ny = raw_centers[index + 1]
            dx, dy = nx - cx, ny - cy
        else:
            px, py = raw_centers[index - 1]
            dx, dy = cx - px, cy - py
        if abs(dx) >= abs(dy):
            shifted_points.append((cx, cy + lane_offset))
        else:
            shifted_points.append((cx + lane_offset, cy))
    for start, end in zip(shifted_points, shifted_points[1:]):
        pygame.draw.line(surface, dark_color, start, end, line_width)
        pygame.draw.line(surface, color, start, end, core_width)
    for cx, cy in shifted_points[1:-1]:
        pygame.draw.circle(surface, (250, 254, 255), (cx, cy), dot_radius)
        pygame.draw.circle(surface, dark_color, (cx, cy), dot_radius, 1)


def _draw_survivor(pygame, surface, loc):
    x, y, w, h = _rect(loc)
    cx = x + w // 2
    s = w / TILE
    sc = lambda value: max(1, int(round(value * s)))
    pygame.draw.circle(surface, COLORS["survivor"], (cx, y + sc(16)), sc(7))
    pygame.draw.rect(surface, COLORS["survivor_clothes"], (cx - sc(8), y + sc(23), sc(16), sc(15)), border_radius=sc(6))
    pygame.draw.line(surface, COLORS["survivor_clothes"], (cx - sc(8), y + sc(28)), (cx - sc(15), y + sc(25)), sc(3))
    pygame.draw.line(surface, COLORS["survivor_clothes"], (cx + sc(8), y + sc(28)), (cx + sc(15), y + sc(25)), sc(3))
    cross = (238, 246, 245)
    badge = (x + w - sc(12), y + sc(13))
    pygame.draw.circle(surface, (225, 74, 84), badge, sc(7))
    pygame.draw.line(surface, cross, (badge[0], badge[1] - sc(4)), (badge[0], badge[1] + sc(4)), sc(2))
    pygame.draw.line(surface, cross, (badge[0] - sc(4), badge[1]), (badge[0] + sc(4), badge[1]), sc(2))


def _draw_robot(pygame, surface, loc):
    x, y, w, h = _rect(loc)
    s = w / TILE
    sc = lambda value: max(1, int(round(value * s)))
    lx = lambda value: x + sc(value)
    ly = lambda value: y + sc(value)

    def rect(left, top, width, height):
        return pygame.Rect(lx(left), ly(top), sc(width), sc(height))

    def circle(cx, cy, radius, color, width=0):
        pygame.draw.circle(surface, color, (lx(cx), ly(cy)), sc(radius), width)

    pygame.draw.ellipse(surface, (24, 29, 35), rect(7, 38, 34, 6))
    pygame.draw.rect(surface, COLORS["robot_tread"], rect(5, 28, 11, 14), border_radius=sc(5))
    pygame.draw.rect(surface, COLORS["robot_tread"], rect(32, 28, 11, 14), border_radius=sc(5))
    for off in (8, 13, 35, 40):
        circle(off, 35, 2, COLORS["robot_tread_light"])

    pygame.draw.rect(surface, COLORS["robot_yellow_dark"], rect(10, 24, 28, 19), border_radius=sc(7))
    pygame.draw.rect(surface, COLORS["robot_body"], rect(11, 22, 26, 19), border_radius=sc(7))
    pygame.draw.rect(surface, (255, 222, 128), rect(14, 24, 20, 3), border_radius=sc(2))
    pygame.draw.rect(surface, COLORS["robot_panel"], rect(15, 28, 16, 8), border_radius=sc(2))
    pygame.draw.rect(surface, (68, 83, 96), rect(17, 30, 7, 4), border_radius=sc(1))
    pygame.draw.rect(surface, (126, 198, 102), rect(26, 30, 4, 3), border_radius=sc(1))
    pygame.draw.rect(surface, (236, 88, 72), rect(32, 30, 4, 3), border_radius=sc(1))

    pygame.draw.rect(surface, COLORS["robot_yellow_dark"], rect(21, 18, 6, 6), border_radius=sc(2))
    pygame.draw.line(surface, COLORS["robot_tread"], (lx(18), ly(15)), (lx(12), ly(10)), sc(2))
    pygame.draw.line(surface, COLORS["robot_tread"], (lx(30), ly(15)), (lx(36), ly(10)), sc(2))
    pygame.draw.line(surface, (255, 223, 82), (lx(24), ly(12)), (lx(24), ly(7)), sc(1))
    circle(24, 6, 3, (255, 223, 82))

    pygame.draw.line(surface, (91, 96, 103), (lx(18), ly(14)), (lx(30), ly(14)), sc(2))
    for ex, ey in ((16, 14), (32, 14)):
        circle(ex, ey, 9, (98, 106, 114))
        circle(ex, ey, 7, COLORS["robot_eye"])
        circle(ex + 1, ey + 1, 3, COLORS["robot_pupil"])
        circle(ex - 3, ey - 3, 2, COLORS["robot_glint"])


def _draw_legend_chip(pygame, surface, font, x, y, label, color, kind="square"):
    icon_y = y + 2
    if kind == "circle":
        pygame.draw.circle(surface, color, (x + 7, icon_y + 7), 7)
    elif kind == "arrow":
        pygame.draw.line(surface, color, (x, icon_y + 7), (x + 15, icon_y + 7), 3)
        pygame.draw.polygon(surface, color, [(x + 16, icon_y + 7), (x + 9, icon_y + 2), (x + 9, icon_y + 12)])
    elif kind == "collapse":
        pygame.draw.polygon(surface, COLORS["rubble_light"], [(x, icon_y + 13), (x + 5, icon_y + 4), (x + 14, icon_y + 6), (x + 16, icon_y + 14)])
        pygame.draw.polygon(surface, color, [(x + 13, icon_y), (x + 7, icon_y + 10), (x + 19, icon_y + 10)])
    elif kind == "start":
        pygame.draw.rect(surface, color, (x, icon_y, 16, 16), 2, border_radius=4)
    else:
        pygame.draw.rect(surface, color, (x, icon_y, 15, 15), border_radius=3)
        pygame.draw.rect(surface, COLORS["grid"], (x, icon_y, 15, 15), 1, border_radius=3)
    text = font.render(label, True, COLORS["muted"])
    surface.blit(text, (x + 20, y))
    return x + 26 + text.get_width()


def _draw_color_legend(pygame, surface, font, x, y, mdp, show_bot=True, show_route=True, show_start=False):
    title = font.render("Key:", True, COLORS["text"])
    surface.blit(title, (x, y))
    symbols = set("".join(mdp.grid.grid))
    stale_terrain = _is_stale_terrain(mdp)
    row_x = x + title.get_width() + 12
    if show_start:
        row_x = _draw_legend_chip(pygame, surface, font, row_x, y, "start", (255, 223, 82), "start")
    if show_bot:
        row_x = _draw_legend_chip(pygame, surface, font, row_x, y, "bot", COLORS["robot_yellow"], "circle")
    if show_route:
        row_x = _draw_legend_chip(pygame, surface, font, row_x, y, "route", COLORS["route"], "arrow")
    row_x = _draw_legend_chip(pygame, surface, font, row_x, y, "survivor", COLORS["survivor"], "circle")
    row_x = _draw_legend_chip(pygame, surface, font, row_x, y, "base", COLORS["base_light"])
    _draw_legend_chip(pygame, surface, font, row_x, y, "collapse", COLORS["collapse"], "collapse")
    row_x = x
    row_y = y + 22
    terrain_label_suffix = " ignored" if stale_terrain else ""
    if "m" in symbols:
        row_x = _draw_legend_chip(pygame, surface, font, row_x, row_y, "sand" + terrain_label_suffix, COLORS["muted"] if stale_terrain else COLORS["sand"])
    if "r" in symbols:
        row_x = _draw_legend_chip(pygame, surface, font, row_x, row_y, "rubble" + terrain_label_suffix, COLORS["muted"] if stale_terrain else COLORS["rubble"])
    if "w" in symbols:
        row_x = _draw_legend_chip(pygame, surface, font, row_x, row_y, "water" + terrain_label_suffix, COLORS["muted"] if stale_terrain else COLORS["water"])
    if "g" in symbols:
        _draw_legend_chip(pygame, surface, font, row_x, row_y, "smoke" + terrain_label_suffix, COLORS["muted"] if stale_terrain else COLORS["smoke"])


def _format_value(value, digits=1):
    threshold = 0.5 * (10 ** -digits)
    if abs(value) < threshold:
        value = 0.0
    return f"{value:.{digits}f}"


def _q_color(value, scale):
    scale = max(scale, 1e-6)
    strength = min(1.0, abs(value) / scale)
    if abs(value) > 1e-9:
        strength = 0.12 + 0.88 * strength
    if value >= 0:
        base = (72, 166, 104)
    else:
        base = (210, 88, 94)
    return tuple(int(232 * (1.0 - strength) + channel * strength) for channel in base)


def _percentile_scale(values, percentile=0.85):
    magnitudes = sorted(abs(value) for value in values if abs(value) > 1e-9)
    if not magnitudes:
        return 1.0
    index = min(len(magnitudes) - 1, max(0, int(round((len(magnitudes) - 1) * percentile))))
    return max(1.0, magnitudes[index])


def _draw_q_triangles(pygame, surface, mdp, agent):
    arrow_font = pygame.font.SysFont("arial", max(9, _tile(mdp) // 4), bold=True)
    q_values = []
    for state in mdp.get_states():
        if state == TERMINAL_STATE:
            continue
        for action in mdp.get_possible_actions(state):
            if action in {"North", "South", "East", "West"}:
                q_values.append(agent.get_q_value(state, action))
    max_abs = _percentile_scale(q_values)

    for row, line in enumerate(mdp.grid.grid):
        for col, ch in enumerate(line):
            if ch == "#":
                continue
            loc = GridLocation(row, col)
            if mdp.grid.is_terminal_tile(loc):
                continue
            legal = [
                action for action in ("North", "South", "West", "East")
                if action in mdp.get_possible_actions(loc)
            ]
            if not legal:
                continue
            rect = pygame.Rect(_rect(loc, mdp))
            x, y, w, h = rect
            cx, cy = x + w // 2, y + h // 2
            specs = {
                "North": [(x, y), (x + w, y), (cx, cy)],
                "South": [(x, y + h), (x + w, y + h), (cx, cy)],
                "West": [(x, y), (x, y + h), (cx, cy)],
                "East": [(x + w, y), (x + w, y + h), (cx, cy)],
            }
            for action, points in specs.items():
                if action not in legal:
                    continue
                value = agent.get_q_value(loc, action)
                pygame.draw.polygon(surface, _q_color(value, max_abs), points)
                pygame.draw.polygon(surface, COLORS["grid"], points, 1)
            best_action = max(legal, key=lambda action: agent.get_q_value(loc, action))
            arrow = ARROWS.get(best_action, ".")
            arrow_label = arrow_font.render(arrow, True, (20, 30, 42))
            radius = max(5, _tile(mdp) // 5)
            pygame.draw.circle(surface, (238, 246, 252), (cx, cy), radius)
            pygame.draw.circle(surface, COLORS["grid"], (cx, cy), radius, 1)
            surface.blit(
                arrow_label,
                (
                    cx - arrow_label.get_width() // 2,
                    cy - arrow_label.get_height() // 2,
                ),
            )


def _draw_start_marker(pygame, surface, mdp):
    rect = pygame.Rect(_rect(mdp.get_start_state(), mdp))
    inset = max(3, rect.width // 8)
    marker = rect.inflate(-2 * inset, -2 * inset)
    pygame.draw.rect(surface, (255, 223, 82), marker, 2, border_radius=max(4, rect.width // 6))


def _draw_grid(pygame, surface, mdp, values_agent=None, q_agent=None, path=None):
    global _ACTIVE_MDP
    _ACTIVE_MDP = mdp
    path_cells = [p for p in (path or []) if p != TERMINAL_STATE]
    path_set = set(path_cells)
    robot_loc = path_cells[-1] if path_cells else mdp.get_start_state()
    tile = _tile(mdp)
    value_font = pygame.font.SysFont("arial", 11 if tile >= 40 else 9)
    arrow_font = pygame.font.SysFont("arial", 15 if tile >= 40 else 11, bold=True)

    for row, line in enumerate(mdp.grid.grid):
        for col, ch in enumerate(line):
            loc = GridLocation(row, col)
            rect = pygame.Rect(_rect(loc, mdp))
            pygame.draw.rect(surface, _tile_color(ch, row, col), rect, border_radius=4)
            _draw_tile_details(pygame, surface, ch, rect)
            pygame.draw.rect(surface, COLORS["grid"], rect, 1, border_radius=4)

    if q_agent is not None:
        _draw_q_triangles(pygame, surface, mdp, q_agent)
        if not path_cells:
            _draw_start_marker(pygame, surface, mdp)

    for i, loc in enumerate(path_cells):
        if loc == robot_loc:
            continue
        prev_loc = path_cells[i - 1] if i > 0 else None
        next_loc = path_cells[i + 1] if i + 1 < len(path_cells) else None
        _draw_route_marker(pygame, surface, loc, prev_loc, next_loc)

    for row, line in enumerate(mdp.grid.grid):
        for col, ch in enumerate(line):
            if ch == "S":
                _draw_survivor(pygame, surface, GridLocation(row, col))
    if (q_agent is None and values_agent is None) or path_cells:
        _draw_robot(pygame, surface, robot_loc)
    if values_agent is not None and not path_cells:
        _draw_start_marker(pygame, surface, mdp)
    if values_agent is not None:
        for row, line in enumerate(mdp.grid.grid):
            for col, ch in enumerate(line):
                if ch == "#":
                    continue
                loc = GridLocation(row, col)
                rect = pygame.Rect(_rect(loc, mdp))
                value = values_agent.get_value(loc)
                label = value_font.render(_format_value(value, 1), True, (20, 30, 42))
                if loc == robot_loc and path_cells:
                    plate = pygame.Rect(rect.x + 2, rect.bottom - label.get_height() - 4, label.get_width() + 5, label.get_height() + 2)
                else:
                    plate = pygame.Rect(rect.x + 2, rect.y + 2, label.get_width() + 5, label.get_height() + 2)
                pygame.draw.rect(surface, (238, 246, 252), plate, border_radius=4)
                surface.blit(label, (plate.x + 2, plate.y + 2))
                arrow = ARROWS.get(values_agent.get_policy(loc), ".")
                arrow_label = arrow_font.render(arrow, True, (22, 90, 150))
                arrow_radius = max(6, tile // 6)
                arrow_center = (rect.right - arrow_radius - 4, rect.bottom - arrow_radius - 4)
                pygame.draw.circle(surface, (238, 246, 252), arrow_center, arrow_radius)
                surface.blit(
                    arrow_label,
                    (
                        arrow_center[0] - arrow_label.get_width() // 2,
                        arrow_center[1] - arrow_label.get_height() // 2,
                    ),
                )


def _draw_hud(pygame, surface, mdp, title, show_policy=True, note_override=None, show_bot=True, show_route=True, show_start=False):
    width, height = _window(mdp)
    hud_y = PADDING + mdp.grid.height * _tile(mdp) + 12
    panel_w = width - PADDING * 2
    pygame.draw.rect(surface, COLORS["panel"], (PADDING, hud_y - 6, panel_w, HUD - 18), border_radius=10)
    title_font = pygame.font.SysFont("arial", 17, bold=True)
    info_font = pygame.font.SysFont("arial", 14)
    legend_font = pygame.font.SysFont("arial", 12)
    left_x = PADDING + 14
    top_y = hud_y + 4
    surface.blit(title_font.render(title, True, COLORS["text"]), (left_x, top_y))
    details = f"MAP: {mdp.grid.name}    noise: {mdp.noise:.2f}    discount: {mdp.discount:.2f}    living reward: {mdp.living_reward:.2f}"
    if _is_stale_terrain(mdp):
        details += "    terrain penalties: ignored"
    surface.blit(info_font.render(details, True, COLORS["text"]), (left_x, top_y + 28))
    _draw_color_legend(
        pygame,
        surface,
        legend_font,
        left_x,
        top_y + 56,
        mdp,
        show_bot=show_bot,
        show_route=show_route,
        show_start=show_start,
    )
    if note_override is not None:
        note = note_override
    elif _is_stale_terrain(mdp):
        note = "Stale stored model ignores terrain penalties; terrain chips show the true site for comparison."
    else:
        note = "Values and policy arrows appear on traversable cells." if show_policy else "Blue route markers show the learned greedy rollout."
    has_terrain = any(ch in "mrwg" for line in mdp.grid.grid for ch in line)
    note_y = top_y + (124 if has_terrain else 102)
    surface.blit(info_font.render(note, True, COLORS["text"]), (left_x, note_y))


def _draw_compare_hud(pygame, surface, mdp, stale_result, learned_result):
    width, height = _window(mdp)
    hud_y = PADDING + mdp.grid.height * _tile(mdp) + 12
    panel_w = width - PADDING * 2
    pygame.draw.rect(surface, COLORS["panel"], (PADDING, hud_y - 6, panel_w, HUD - 18), border_radius=10)
    title_font = pygame.font.SysFont("arial", 17, bold=True)
    info_font = pygame.font.SysFont("arial", 14)
    legend_font = pygame.font.SysFont("arial", 12)
    left_x = PADDING + 14
    top_y = hud_y + 4
    surface.blit(title_font.render("Stale map comparison", True, COLORS["text"]), (left_x, top_y))
    details = (
        f"MAP: {mdp.grid.name}    stale return: {stale_result['reward']:.2f}    "
        f"learned return: {learned_result['reward']:.2f}"
    )
    surface.blit(info_font.render(details, True, COLORS["text"]), (left_x, top_y + 28))
    row_x = left_x
    row_y = top_y + 56
    label = legend_font.render("Key:", True, COLORS["text"])
    surface.blit(label, (row_x, row_y))
    row_x += label.get_width() + 12
    row_x = _draw_legend_chip(pygame, surface, legend_font, row_x, row_y, "bot", COLORS["robot_yellow"], "circle")
    row_x = _draw_legend_chip(pygame, surface, legend_font, row_x, row_y, "stale route", COLORS["route"], "arrow")
    row_x = _draw_legend_chip(pygame, surface, legend_font, row_x, row_y, "learned route", COLORS["learned_route"], "arrow")
    row_x = _draw_legend_chip(pygame, surface, legend_font, row_x, row_y, "water", COLORS["water"])
    _draw_legend_chip(pygame, surface, legend_font, row_x, row_y, "base", COLORS["base_light"])
    if any(ch in "mrwg" for row in mdp.grid.grid for ch in row):
        note = "Stored planning ignores terrain costs; the learner samples the true flooded avenue."
    else:
        note = "This map has no terrain, so the stored and true models agree."
    surface.blit(info_font.render(note, True, COLORS["text"]), (left_x, top_y + 102))


def show_values(mdp, agent, title=None):
    pygame = _pygame()
    pygame.init()
    surface = pygame.display.set_mode(_window(mdp))
    pygame.display.set_caption("Rescue Robot Project 3")
    clock = pygame.time.Clock()
    title = title or "Value estimates and greedy rescue policy"
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        surface.fill(COLORS["bg"])
        _draw_grid(pygame, surface, mdp, values_agent=agent)
        _draw_hud(pygame, surface, mdp, title, show_policy=True, show_bot=False, show_route=False, show_start=True)
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


def show_route_comparison(mdp, stale_result, learned_result):
    pygame = _pygame()
    pygame.init()
    surface = pygame.display.set_mode(_window(mdp))
    pygame.display.set_caption("Rescue Robot Project 3")
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        surface.fill(COLORS["bg"])
        _draw_grid(pygame, surface, mdp)
        lane = max(5, _tile(mdp) // 6)
        _draw_route_line(pygame, surface, mdp, learned_result["path"], COLORS["learned_route"], COLORS["learned_route_dark"], lane)
        _draw_route_line(pygame, surface, mdp, stale_result["path"], COLORS["route"], COLORS["route_dark"], -lane)
        _draw_robot(pygame, surface, mdp.get_start_state())
        _draw_compare_hud(pygame, surface, mdp, stale_result, learned_result)
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


def animate_path(mdp, path, delay=0.25):
    pygame = _pygame()
    pygame.init()
    surface = pygame.display.set_mode(_window(mdp))
    pygame.display.set_caption("Rescue Robot Project 3")
    clock = pygame.time.Clock()
    for i in range(len(path)):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        surface.fill(COLORS["bg"])
        _draw_grid(pygame, surface, mdp, path=path[: i + 1])
        _draw_hud(pygame, surface, mdp, "Learned greedy rescue rollout", show_policy=False, show_bot=True, show_route=True)
        pygame.display.flip()
        end = time.time() + delay
        while time.time() < end:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            clock.tick(30)
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False
        clock.tick(30)
    pygame.quit()


def watch_learning(mdp, agent, episodes=120, seed=7, delay=0.05):
    from rescue_core.environment import run_greedy_episode, run_learning_episode

    pygame = _pygame()
    pygame.init()
    surface = pygame.display.set_mode(_window(mdp))
    pygame.display.set_caption("Rescue Robot Project 3")
    clock = pygame.time.Clock()
    result = None
    for episode in range(episodes):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return run_greedy_episode(agent, mdp, seed=seed + 1000)
        run_learning_episode(agent, mdp, seed=seed + episode)
        if episode % 2 == 0 or episode == episodes - 1:
            surface.fill(COLORS["bg"])
            _draw_grid(pygame, surface, mdp, q_agent=agent)
            _draw_hud(
                pygame,
                surface,
                mdp,
                f"Live learning episode {episode + 1}/{episodes}",
                show_policy=False,
                note_override="Four color triangles encode North, South, West, and East Q-values; the center arrow marks the current best action.",
                show_bot=False,
                show_route=False,
                show_start=True,
            )
            pygame.display.flip()
        end = time.time() + delay
        while time.time() < end:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return run_greedy_episode(agent, mdp, seed=seed + 1000)
            clock.tick(30)

    result = run_greedy_episode(agent, mdp, seed=seed + 1000)
    path = result["path"]
    for i in range(len(path)):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return result
        surface.fill(COLORS["bg"])
        _draw_grid(pygame, surface, mdp, q_agent=agent, path=path[: i + 1])
        _draw_hud(
            pygame,
            surface,
            mdp,
            "Greedy rollout after live learning",
            show_policy=False,
            note_override="Blue route markers show the final greedy rollout over the learned Q-values.",
            show_bot=True,
            show_route=True,
        )
        pygame.display.flip()
        clock.tick(8)

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False
        clock.tick(30)
    pygame.quit()
    return result
