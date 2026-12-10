# -*- coding: utf-8 -*-
"""工作空间标定套件——机器事实的一次性全量采集（与任务无关）。

一条命令产出全部边界表并写进机型配置：
  阶段 1  方位扫描（r=5.2, z=0.0，每 30°）→ 可挖扇区 dig_bearing_range_deg
  阶段 2  扇区内 z_floor 梯子（各半径自适应升降）→ dig_z_floor_at_radius_m
  阶段 3  两张表直接写回 --config 指定的 yaml（幂等：已有则刷新数值）

所有标定点选在料堆之外的平地、彼此错开 ≥60°，卸料统一走 +X 固定点。
产出原始记录 JSON 到 --out 供复核。

用法：
  python extensions/jiuwen_agx/scripts/eval/calibrate_workspace.py \
    --config extensions/jiuwen_agx/configs/agx_excavator/agx_excavator.215f.local.yaml \
    --radii 4.8,5.0,5.2,5.4,5.6
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from jiuwensymbiosis.utils import clear_proxy_env  # noqa: E402

clear_proxy_env()

import yaml  # noqa: E402
from jiuwensymbiosis._extensions import discover_adapter_builders  # noqa: E402

# 料堆之外的平地方位（避开 pile x 3.4-6.6 / y 0.4-3.6），彼此 ≥60°
SWEEP_BEARINGS = list(range(0, 360, 30))
Z_LADDER_START = 0.0
Z_STEP = 0.15
Z_LIMIT = -0.45
MAX_DIGS_PER_POINT = 6
DUMP_RADIUS = 5.4
DUMP_BEARING = 0.0


def _stall_error(error: str) -> float | None:
    match = re.search(r"停在 ([\d.]+) m", error)
    return float(match.group(1)) if match else None


def _bearing_ok(x: float, y: float, sector: list[float]) -> bool:
    lo, hi = sector
    b = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return (lo <= b <= hi) if lo <= hi else (b >= lo or b <= hi)


def _surface_at(api, x: float, y: float) -> float | None:
    scan = api.sample_terrain(x, y, radius_m=0.6, step_m=0.3)
    pts = [p for p in scan.get("points", []) if p.get("z") is not None]
    if not pts:
        return None
    return min(pts, key=lambda p: (p["x"] - x) ** 2 + (p["y"] - y) ** 2)["z"]


def _sweep_sector(api, radius: float, z: float, records: list[dict]) -> list[float] | None:
    """阶段 1：方位扫描 → 跨度最大的连续 ok 区段（[0,360)，hi<lo 跨 0）。"""
    oks: list[int] = []
    for bearing in SWEEP_BEARINGS:
        x = round(radius * math.cos(math.radians(bearing)), 3)
        y = round(radius * math.sin(math.radians(bearing)), 3)
        res = api.dig_soil(dig_x_m=x, dig_y_m=y, dig_z_m=z)
        err = str(res.get("error") or "")
        ok = bool(res.get("ok"))
        records.append(
            {
                "phase": "sector",
                "radius": radius,
                "bearing_deg": bearing,
                "z": z,
                "ok": ok,
                "stall_error_m": None if ok else _stall_error(err),
                "error": err[:160],
            }
        )
        print(f"[calib] sector b={bearing:3d}° ok={ok} stall={records[-1]['stall_error_m']}", flush=True)
        if ok:
            oks.append(bearing)
            dx = round(DUMP_RADIUS * math.cos(math.radians(DUMP_BEARING)), 3)
            dy = round(DUMP_RADIUS * math.sin(math.radians(DUMP_BEARING)), 3)
            dump = api.dump_soil(dump_x_m=dx, dump_y_m=dy, dump_z_m=3.5)
            if not dump.get("ok"):
                api.release_effector()
    if not oks:
        return None
    # 环形最大连续段：跨 0 的段要把 ok 点展开到第二、三圈
    # （例：ok=[0,330] → 段 [330, 360+0] 即跨 0 的 [330, 0]；
    #   ok=[0,30,330] → [330, 390] 即 [330, 30]；全 ok → 跨满一圈）
    best_lo, best_hi, best_span = float(oks[0]), float(oks[0]), -1.0
    for start in sorted(oks):
        lo = prev = float(start)
        while prev - lo < 360.0:  # 走满一圈 = 全向可挖，无需再展开
            nxt = None
            for b in sorted(oks):
                for cand in (float(b) + 360.0 * k for k in range(3)):
                    if cand > prev and cand - prev <= 30.0 and (nxt is None or cand < nxt):
                        nxt = cand
            if nxt is None:
                break
            prev = nxt
        if prev - lo > best_span:
            best_lo, best_hi, best_span = lo, prev, prev - lo
    if best_span >= 360.0:
        return [0.0, 360.0]  # 全向：verify 的界内判定恒真
    return [best_lo % 360.0, best_hi % 360.0]


def _z_floor_ladder(api, radius: float, bearing: float, records: list[dict]) -> float | None:
    """阶段 2：扇区内一个半径的自适应 z 梯子 → min-ok z。"""
    x = round(radius * math.cos(math.radians(bearing)), 3)
    y = round(radius * math.sin(math.radians(bearing)), 3)
    surface = _surface_at(api, x, y)
    print(f"[calib] floor r={radius:.1f} b={bearing:.0f}° ({x},{y}) surface={surface}", flush=True)
    tested: set[float] = set()
    z = Z_LADDER_START
    z_floor: float | None = None
    digs = 0
    while digs < MAX_DIGS_PER_POINT and z >= Z_LIMIT and z not in tested:
        tested.add(z)
        digs += 1
        res = api.dig_soil(dig_x_m=x, dig_y_m=y, dig_z_m=z)
        err = str(res.get("error") or "")
        ok = bool(res.get("ok"))
        kind = ""
        if not ok:
            kind = "stall" if ("entry" in err or "press" in err) else (
                "unproductive" if ("载" in err or "load" in err.lower()) else "other"
            )
        records.append(
            {
                "phase": "floor",
                "radius": radius,
                "bearing_deg": bearing,
                "z": z,
                "ok": ok,
                "kind": kind,
                "error": err[:160],
            }
        )
        print(f"[calib] floor r={radius:.1f} z={z:+.2f} ok={ok} kind={kind}", flush=True)
        if ok:
            z_floor = z
            z -= Z_STEP
        elif kind == "stall":
            if z_floor is not None:
                break
            z += Z_STEP
        elif kind == "unproductive":
            z_floor = z
            z -= Z_STEP
        else:
            break
        if ok:
            dx = round(DUMP_RADIUS * math.cos(math.radians(DUMP_BEARING)), 3)
            dy = round(DUMP_RADIUS * math.sin(math.radians(DUMP_BEARING)), 3)
            dump = api.dump_soil(dump_x_m=dx, dump_y_m=dy, dump_z_m=3.5)
            if not dump.get("ok"):
                api.release_effector()
    return z_floor


def _write_config_tables(config_path: Path, sector: list[float], floors: dict[str, float | None]) -> None:
    """把两张表写回 yaml（幂等）：已有键刷新数值，没有则插在 reach_max_m 后。"""
    text = config_path.read_text(encoding="utf-8")
    sector_line = f"      dig_bearing_range_deg: [{sector[0]:.1f}, {sector[1]:.1f}]"
    floor_pairs = [
        f"[{float(r):.1f}, {float(v):.2f}]"
        for r, v in sorted(floors.items(), key=lambda kv: float(kv[0]))
        if v is not None
    ]
    floor_line = "      dig_z_floor_at_radius_m: [" + ", ".join(floor_pairs) + "]"
    if "dig_bearing_range_deg" in text:
        text = re.sub(
            r"^      dig_bearing_range_deg: \[.*\]\s*$",
            sector_line,
            text,
            flags=re.M,
        )
    else:
        match = list(re.finditer(r"^      reach_max_m: [.\d]+\s*$", text, re.M))
        if match:
            pos = match[0].end()
            text = text[:pos] + "\n" + sector_line + text[pos:]
        else:
            raise SystemExit(f"config 缺 reach_max_m 锚点：{config_path}")
    if "dig_z_floor_at_radius_m" in text and floor_pairs:
        text = re.sub(
            r"^      dig_z_floor_at_radius_m: \[.*\]\s*$",
            floor_line,
            text,
            flags=re.M,
        )
    elif floor_pairs:
        pos = text.find(sector_line)
        assert pos >= 0, "sector line missing after write"
        line_end = text.find("\n", pos) + 1
        text = text[:line_end] + floor_line + "\n" + text[line_end:]
    config_path.write_text(text, encoding="utf-8")
    yaml.safe_load(text)  # 写完必须还能解析
    print(f"[calib] config tables written: {config_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="机型 yaml；标定表直接写回此文件")
    parser.add_argument("--radii", default="4.8,5.0,5.2,5.4,5.6")
    parser.add_argument("--sector-radius", type=float, default=5.2)
    parser.add_argument("--out", default="extensions/jiuwen_agx/runtime/eval/workspace_calib.json")
    args = parser.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    adapter = str(raw.get("adapter") or "agx_excavator")
    session = discover_adapter_builders()[adapter].from_yaml(args.config)

    radii = [float(v) for v in args.radii.split(",")]
    records: list[dict] = []
    floors: dict[str, float | None] = {}
    sector: list[float] | None = None

    with session:
        api = session.api
        print("[calib] phase 1: bearing sweep -> sector", flush=True)
        sector = _sweep_sector(api, args.sector_radius, Z_LADDER_START, records)
        if sector is None:
            raise SystemExit("扇区扫描没有任何成功方位——先检查机器/场景再标定")
        print(f"[calib] sector = {sector}", flush=True)
        print("[calib] phase 2: z_floor ladders inside sector", flush=True)
        for radius in radii:
            bearing = (sector[0] + sector[1]) / 2.0
            if sector[0] > sector[1]:  # 跨 0 扇区的中点
                bearing = ((sector[0] + sector[1] + 360) / 2.0) % 360.0
            floors[str(radius)] = _z_floor_ladder(api, radius, bearing, records)
        print(f"[calib] floors = {floors}", flush=True)
        api.home()

    _write_config_tables(Path(args.config), sector, floors)
    out = {"sector_deg": sector, "z_floor": floors, "records": records}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
