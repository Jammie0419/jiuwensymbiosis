# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""任务无关地形分析原语 — 任何任务类都可复用的纯几何函数。

输入统一是 :class:`HeightGrid`（对采样点的规则网格化）；输出是几何事实：
坡度、极值、剖面、分段、下行路径、A→B 候选走廊。这里不出现任务类名词——
「路线选项」就是从 A 到 B 的走廊候选及其代价，任务语义（挖沟/引水/填坑…）
由上层技能文本与工作单赋予。分层判据：几何/物理事实 = 确定性工具，策略与
权衡 = 智能体。
"""

from __future__ import annotations

import heapq
import math
import statistics
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HeightGrid",
    "grid_from_points",
    "ascii_render",
    "surface_stats",
    "slope_grid",
    "extrema",
    "profile",
    "segment_line",
    "flow_path",
    "route_options",
    "connectivity",
]

_ASCII_CHARS = " .:-=+*#%@"


@dataclass
class HeightGrid:
    """规则采样高度网格。``z[row][col]``，row 沿 +Y、col 沿 +X（基座系，米）。"""

    z: list[list[float | None]]
    x0_m: float
    y0_m: float
    dx_m: float

    @property
    def rows(self) -> int:
        return len(self.z)

    @property
    def cols(self) -> int:
        return len(self.z[0]) if self.z else 0

    def x_at(self, col: int) -> float:
        return self.x0_m + col * self.dx_m

    def y_at(self, row: int) -> float:
        return self.y0_m + row * self.dx_m

    def cell_of(self, x_m: float, y_m: float) -> tuple[int, int]:
        """World coords → nearest ``(row, col)``, clamped into the grid."""
        col = int(round((float(x_m) - self.x0_m) / self.dx_m))
        row = int(round((float(y_m) - self.y0_m) / self.dx_m))
        row = min(max(row, 0), self.rows - 1)
        col = min(max(col, 0), self.cols - 1)
        return row, col

    def z_at(self, x_m: float, y_m: float) -> float | None:
        row, col = self.cell_of(x_m, y_m)
        return self.z[row][col]

    def covers(self, x_m: float, y_m: float) -> bool:
        xmax = self.x0_m + (self.cols - 1) * self.dx_m
        ymax = self.y0_m + (self.rows - 1) * self.dx_m
        return (
            self.x0_m - 1e-9 <= float(x_m) <= xmax + 1e-9
            and self.y0_m - 1e-9 <= float(y_m) <= ymax + 1e-9
        )


def grid_from_points(
    points: Sequence[Mapping[str, Any]], *, step_m: float
) -> HeightGrid:
    """采样点（``{x, y, z|None}``）→ 规则网格。z 未知处保持 None。"""
    xs = [float(p["x"]) for p in points]
    ys = [float(p["y"]) for p in points]
    x0, y0 = min(xs), min(ys)
    cols = int(round((max(xs) - x0) / step_m)) + 1
    rows = int(round((max(ys) - y0) / step_m)) + 1
    if rows * cols > 8000:
        raise ValueError(f"grid too dense: {rows}x{cols} — increase step_m")
    z: list[list[float | None]] = [[None] * cols for _ in range(rows)]
    for p in points:
        col = int(round((float(p["x"]) - x0) / step_m))
        row = int(round((float(p["y"]) - y0) / step_m))
        if 0 <= row < rows and 0 <= col < cols:
            zv = p.get("z")
            z[row][col] = float(zv) if zv is not None else None
    return HeightGrid(z=z, x0_m=x0, y0_m=y0, dx_m=float(step_m))


def ascii_render(g: HeightGrid) -> str:
    """高度网格 → ASCII 图：字符越密地势越高，``?`` = 无数据。首行 = 最大 Y。"""
    known = [zv for row in g.z for zv in row if zv is not None]
    if not known:
        return "\n".join("?" * g.cols for _ in range(g.rows))
    zmin, zmax = min(known), max(known)
    span = (zmax - zmin) or 1.0
    lines: list[str] = []
    for row in range(g.rows - 1, -1, -1):
        chars = []
        for zv in g.z[row]:
            if zv is None:
                chars.append("?")
                continue
            idx = int(round((zv - zmin) / span * (len(_ASCII_CHARS) - 1)))
            chars.append(_ASCII_CHARS[max(0, min(len(_ASCII_CHARS) - 1, idx))])
        lines.append("".join(chars))
    return "\n".join(lines)


def surface_stats(g: HeightGrid) -> dict[str, Any]:
    known = [zv for row in g.z for zv in row if zv is not None]
    if not known:
        return {"z_min_m": None, "z_max_m": None, "z_mean_m": None, "coverage": 0.0}
    total = g.rows * g.cols
    return {
        "z_min_m": round(min(known), 3),
        "z_max_m": round(max(known), 3),
        "z_mean_m": round(sum(known) / len(known), 3),
        "coverage": round(len(known) / total, 3) if total else 0.0,
    }


def boundary_ground_ref(g: HeightGrid) -> float | None:
    """工作面边界环的中位高度——当地地面的稳健参考值。

    料堆在取景中心，边界环是它外围的地面；用中位数避免个别边界格被
    料堆/坑洞污染。没有已知边界点时返回 None（不猜地面）。
    """
    vals: list[float] = []
    for c in range(g.cols):
        for r in (0, g.rows - 1):
            zv = g.z[r][c]
            if zv is not None:
                vals.append(float(zv))
    for r in range(g.rows):
        for c in (0, g.cols - 1):
            zv = g.z[r][c]
            if zv is not None:
                vals.append(float(zv))
    if not vals:
        return None
    return round(float(statistics.median(vals)), 3)


def slope_grid(g: HeightGrid) -> list[list[float | None]]:
    """逐格最大坡度（度，对 4 邻域）；无数据邻域的格子为 None。"""
    out: list[list[float | None]] = [[None] * g.cols for _ in range(g.rows)]
    for r in range(g.rows):
        for c in range(g.cols):
            z0 = g.z[r][c]
            if z0 is None:
                continue
            best = 0.0
            found = False
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < g.rows and 0 <= nc < g.cols):
                    continue
                z1 = g.z[nr][nc]
                if z1 is None:
                    continue
                run = g.dx_m * (abs(dr) + abs(dc))
                best = max(best, math.degrees(math.atan2(abs(z1 - z0), run)))
                found = True
            out[r][c] = round(best, 1) if found else None
    return out


def extrema(g: HeightGrid, *, k: int = 3, mode: str = "min") -> list[dict[str, Any]]:
    """局部极值点（8 邻域内全已知且严格更低/更高），按高度排序取前 k。"""
    sign = 1.0 if mode == "min" else -1.0
    out: list[dict[str, Any]] = []
    for r in range(1, g.rows - 1):
        for c in range(1, g.cols - 1):
            z0 = g.z[r][c]
            if z0 is None:
                continue
            neigh = [
                g.z[r + dr][c + dc]
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0)
            ]
            if any(n is None for n in neigh):
                continue
            if sign * z0 < sign * min(neigh):
                out.append(
                    {
                        "x_m": round(g.x_at(c), 3),
                        "y_m": round(g.y_at(r), 3),
                        "z_m": round(z0, 3),
                    }
                )
    out.sort(key=lambda e: sign * e["z_m"])
    return out[:k]


def profile(
    g: HeightGrid, p0: Sequence[float], p1: Sequence[float], n: int = 48
) -> dict[str, Any]:
    """两点直线的高程剖面：逐点采样 + 落差/最大爬升摘要。"""
    n = max(2, int(n))
    samples: list[dict[str, Any]] = []
    for i in range(n):
        t = i / (n - 1)
        x = float(p0[0]) + t * (float(p1[0]) - float(p0[0]))
        y = float(p0[1]) + t * (float(p1[1]) - float(p0[1]))
        z = g.z_at(x, y)
        samples.append(
            {
                "t": round(t, 3),
                "x_m": round(x, 3),
                "y_m": round(y, 3),
                "z_m": round(z, 3) if z is not None else None,
            }
        )
    zs = [s["z_m"] for s in samples if s["z_m"] is not None]
    max_up = 0.0
    prev: float | None = None
    for s in samples:
        if s["z_m"] is None:
            continue
        if prev is not None:
            max_up = max(max_up, s["z_m"] - prev)
        prev = s["z_m"]
    return {
        "samples": samples,
        "drop_m": round(zs[0] - zs[-1], 3) if len(zs) >= 2 else None,
        "max_up_m": round(max_up, 3),
        "z_min_m": round(min(zs), 3) if zs else None,
        "z_max_m": round(max(zs), 3) if zs else None,
    }


def segment_line(
    p0: Sequence[float], p1: Sequence[float], seg_len_m: float
) -> list[list[float]]:
    """A→B 按段长切分：返回含端点的折线顶点（米）。"""
    dist = math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
    n = max(1, int(math.ceil(dist / float(seg_len_m))))
    return [
        [
            round(float(p0[0]) + i * (float(p1[0]) - float(p0[0])) / n, 3),
            round(float(p0[1]) + i * (float(p1[1]) - float(p0[1])) / n, 3),
        ]
        for i in range(n + 1)
    ]


def flow_path(
    g: HeightGrid, x_m: float, y_m: float, *, max_cells: int = 400
) -> dict[str, Any]:
    """从一点出发的贪心最陡下行路径：水会往哪流、流到哪停。任务无关事实。"""
    if not g.covers(x_m, y_m):
        return {"ok": False, "reason": "起点在网格外"}
    r, c = g.cell_of(x_m, y_m)
    z0 = g.z[r][c]
    if z0 is None:
        return {"ok": False, "reason": "起点高度未知"}
    path: list[dict[str, Any]] = [
        {"x_m": round(g.x_at(c), 3), "y_m": round(g.y_at(r), 3), "z_m": round(z0, 3)}
    ]
    total_drop = 0.0
    cur = (r, c)
    cur_z = z0
    for _ in range(int(max_cells)):
        best: tuple[float, int, int] | None = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = cur[0] + dr, cur[1] + dc
                if not (0 <= nr < g.rows and 0 <= nc < g.cols):
                    continue
                zn = g.z[nr][nc]
                if zn is None:
                    continue
                if zn < cur_z - 1e-9 and (best is None or zn < best[0]):
                    best = (zn, nr, nc)
        if best is None:
            break
        total_drop += cur_z - best[0]
        cur = (best[1], best[2])
        cur_z = best[0]
        path.append(
            {
                "x_m": round(g.x_at(cur[1]), 3),
                "y_m": round(g.y_at(cur[0]), 3),
                "z_m": round(cur_z, 3),
            }
        )
    on_border = cur[0] in (0, g.rows - 1) or cur[1] in (0, g.cols - 1)
    return {
        "ok": True,
        "path": path,
        "total_drop_m": round(total_drop, 3),
        "reached_boundary": on_border,
        "stuck_at": None if on_border else path[-1],
    }


def _dijkstra(
    g: HeightGrid,
    start: tuple[int, int],
    goal: tuple[int, int],
    cost_fn: Any,
) -> list[tuple[int, int]] | None:
    """网格最短路（8 邻域，只走已知 z 的格子）；不可达返回 None。"""
    if start == goal:
        return [start]
    dist = {start: 0.0}
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    while heap:
        d, cur = heapq.heappop(heap)
        if cur == goal:
            break
        if d > dist.get(cur, math.inf):
            continue
        r, c = cur
        z_from = g.z[r][c]
        if z_from is None:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < g.rows and 0 <= nc < g.cols):
                    continue
                z_to = g.z[nr][nc]
                if z_to is None:
                    continue
                nd = d + cost_fn(g.dx_m * math.hypot(dr, dc), z_from, z_to)
                if nd < dist.get((nr, nc), math.inf):
                    dist[(nr, nc)] = nd
                    prev[(nr, nc)] = cur
                    heapq.heappush(heap, (nd, (nr, nc)))
    if goal not in dist:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def _cell_path_stats(g: HeightGrid, cells: list[tuple[int, int]]) -> dict[str, Any]:
    pts = [(g.x_at(c), g.y_at(r)) for r, c in cells]
    length = sum(
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    )
    zs = [g.z[r][c] for r, c in cells if g.z[r][c] is not None]
    max_up = 0.0
    for i in range(1, len(zs)):
        max_up = max(max_up, zs[i] - zs[i - 1])
    return {
        "length_m": round(length, 3),
        "drop_m": round(zs[0] - zs[-1], 3) if len(zs) >= 2 else None,
        "max_up_m": round(max_up, 3),
        "z_min_m": round(min(zs), 3) if zs else None,
        "z_max_m": round(max(zs), 3) if zs else None,
    }


def route_options(
    g: HeightGrid,
    a: Sequence[float],
    b: Sequence[float],
    *,
    k: int = 3,
) -> dict[str, Any]:
    """A→B 候选走廊（确定性，任务无关）：直线 / 最缓坡 / 最低洼，各带代价。

    代价 = 长度 × (1 + 4×最大爬升)，爬升是走廊质量的一阶恶因子。候选由
    几何算出，智能体只择优——不编坐标。
    """
    if not (g.covers(float(a[0]), float(a[1])) and g.covers(float(b[0]), float(b[1]))):
        return {"ok": False, "reason": "端点在网格外（先扩大取景再求路线）"}
    ar, ac = g.cell_of(float(a[0]), float(a[1]))
    br, bc = g.cell_of(float(b[0]), float(b[1]))
    za, zb = g.z[ar][ac], g.z[br][bc]
    if za is None or zb is None:
        return {"ok": False, "reason": "端点高度未知（采样覆盖不到）"}
    known = [zv for row in g.z for zv in row if zv is not None]
    zmin, zmax = (min(known), max(known)) if known else (0.0, 1.0)
    zspan = (zmax - zmin) or 1.0

    options: list[dict[str, Any]] = []
    straight_prof = profile(g, a, b, n=48)
    straight_len = math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
    options.append(
        {
            "kind": "straight",
            "waypoints_m": [
                [round(float(a[0]), 3), round(float(a[1]), 3)],
                [round(float(b[0]), 3), round(float(b[1]), 3)],
            ],
            "drop_m": straight_prof["drop_m"],
            "max_up_m": straight_prof["max_up_m"],
            "z_min_m": straight_prof["z_min_m"],
            "z_max_m": straight_prof["z_max_m"],
            "length_m": round(straight_len, 3),
            "cost": round(straight_len * (1 + 4 * straight_prof["max_up_m"]), 3),
        }
    )

    def cost_gentle(step: float, z_from: float, z_to: float) -> float:
        climb = z_to - z_from
        return step * (1 + 8 * max(0.0, climb) + 0.5 * max(0.0, -climb))

    def cost_low(step: float, z_from: float, z_to: float) -> float:
        return step * (1 + (z_to - zmin) / zspan)

    kept: list[set[tuple[int, int]]] = []
    for kind, fn in (("gentlest", cost_gentle), ("lowest", cost_low)):
        cells = _dijkstra(g, (ar, ac), (br, bc), fn)
        if cells is None:
            continue
        cellset = set(cells)
        if any(
            len(cellset & prev) / max(1, len(cellset | prev)) > 0.85 for prev in kept
        ):
            continue  # 与已有候选基本同一条走廊 → 不重复出
        kept.append(cellset)
        stats = _cell_path_stats(g, cells)
        idxs = sorted({int(round(i * (len(cells) - 1) / 8)) for i in range(9)})
        waypoints = [
            [round(g.x_at(cells[i][1]), 3), round(g.y_at(cells[i][0]), 3)] for i in idxs
        ]
        options.append(
            {
                "kind": kind,
                "waypoints_m": waypoints,
                **stats,
                "cost": round(stats["length_m"] * (1 + 4 * stats["max_up_m"]), 3),
            }
        )

    options.sort(key=lambda o: o["cost"])
    return {"ok": True, "options": options[: max(1, int(k))]}


def connectivity(
    g: HeightGrid, a: Sequence[float], b: Sequence[float], *, eps_m: float = 0.05
) -> dict[str, Any]:
    """是否存在「不爬坡」的 A→B 路径（每步 z 升高 ≤ eps）——下行连通性判定。"""
    if not (g.covers(float(a[0]), float(a[1])) and g.covers(float(b[0]), float(b[1]))):
        return {"ok": False, "reason": "端点在网格外", "visited": 0}
    ar, ac = g.cell_of(float(a[0]), float(a[1]))
    br, bc = g.cell_of(float(b[0]), float(b[1]))
    za, zb = g.z[ar][ac], g.z[br][bc]
    if za is None or zb is None:
        return {"ok": False, "reason": "端点高度未知", "visited": 0}
    seen = {(ar, ac)}
    queue: deque[tuple[int, int]] = deque([(ar, ac)])
    while queue:
        r, c = queue.popleft()
        if (r, c) == (br, bc):
            return {"ok": True, "drop_m": round(za - zb, 3), "visited": len(seen)}
        z0 = g.z[r][c]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if (nr, nc) in seen or not (0 <= nr < g.rows and 0 <= nc < g.cols):
                    continue
                z1 = g.z[nr][nc]
                if z1 is None or z1 > z0 + float(eps_m):
                    continue
                seen.add((nr, nc))
                queue.append((nr, nc))
    return {"ok": False, "drop_m": round(za - zb, 3), "visited": len(seen)}
