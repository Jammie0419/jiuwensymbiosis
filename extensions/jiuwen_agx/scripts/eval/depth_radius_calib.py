# -*- coding: utf-8 -*-
"""半径 × 可达下限（z_min）标定实验：在平地上按方位分散布点，逐点试挖。

量的是机器事实——"碗"形工作空间：远半径处铲尖能到的最低高度会抬高。
每个半径一条自适应梯子：从 z=0.0 起，成功则 -0.15 加深、entry 卡滞则
+0.15 抬高（已试过的跳过），最多 6 挖；挖成功即卸料（固定在 +X 方向、
半径夹进卸料带的点，避开全部挖点方位）。

产出 runtime/eval/depth_radius.json：逐次尝试记录 + 每半径的 min-ok-z
（即 z_floor），据此写机型配置 dig_z_floor_at_radius_m（verify_dig_point
的 api 包装据此在规划期拒绝过深挖点）。

用法：
  python extensions/jiuwen_agx/scripts/eval/depth_radius_calib.py \
    --config extensions/jiuwen_agx/configs/agx_excavator/agx_excavator.215f.brain-e2e.local.yaml \
    --radii 4.8,5.0,5.2,5.4,5.6 \
    --out extensions/jiuwen_agx/runtime/eval/depth_radius.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from jiuwensymbiosis.utils import clear_proxy_env  # noqa: E402

clear_proxy_env()

import yaml  # noqa: E402
from jiuwensymbiosis._extensions import discover_adapter_builders  # noqa: E402

# 每个半径一个方位（度）：全部落在料堆（x 3.4-6.6 / y 0.4-3.6）之外的平地，
# 且彼此相隔 ≥60°，孔与孔互不干扰；卸料统一走 bearing 0（+X，y<0.4 也是平地）。
DIG_BEARINGS_DEG = [90.0, 150.0, 210.0, 270.0, 330.0]
DUMP_BEARING_DEG = 0.0
Z_LADDER_START = 0.0
Z_STEP = 0.15
Z_LIMIT = -0.45
MAX_DIGS_PER_RADIUS = 6


def _surface_at(api, x: float, y: float) -> float | None:
    scan = api.sample_terrain(x, y, radius_m=0.6, step_m=0.3)
    pts = [p for p in scan.get("points", []) if p.get("z") is not None]
    if not pts:
        return None
    return min(pts, key=lambda p: (p["x"] - x) ** 2 + (p["y"] - y) ** 2)["z"]


def _classify(error: str) -> str:
    if "entry" in error or "press" in error:
        return "stall"  # 铲尖位姿不可达（碗底）——我们要的下边界
    if "载" in error or "load" in error.lower():
        return "unproductive"  # 够得到但没吃料（太浅）——可达，记为上边界外
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--radii", default="4.8,5.0,5.2,5.4,5.6")
    parser.add_argument("--bearing", type=float, default=None, help="覆盖逐半径方位（扇区标定用，如 0=正前）")
    parser.add_argument("--out", default="extensions/jiuwen_agx/runtime/eval/depth_radius.json")
    args = parser.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    adapter = str(raw.get("adapter") or "agx_excavator")
    builders = discover_adapter_builders()
    session = builders[adapter].from_yaml(args.config)

    radii = [float(v) for v in args.radii.split(",")]
    records: list[dict] = []
    per_radius: dict[str, float | None] = {}

    with session:
        api = session.api
        for i, radius in enumerate(radii):
            bearing = (
                float(args.bearing)
                if args.bearing is not None
                else DIG_BEARINGS_DEG[i % len(DIG_BEARINGS_DEG)]
            )
            x = round(radius * math.cos(math.radians(bearing)), 3)
            y = round(radius * math.sin(math.radians(bearing)), 3)
            surface = _surface_at(api, x, y)
            print(f"[calib] r={radius:.1f} bearing={bearing:.0f}° point=({x},{y}) surface={surface}", flush=True)

            tested: set[float] = set()
            z = Z_LADDER_START
            z_floor: float | None = None
            digs = 0
            while digs < MAX_DIGS_PER_RADIUS:
                if z in tested or z < Z_LIMIT:
                    break
                tested.add(z)
                digs += 1
                print(f"[calib]   try z={z:+.2f} (depth={(-z):+.2f} below z=0 plane)", flush=True)
                res = api.dig_soil(dig_x_m=x, dig_y_m=y, dig_z_m=z)
                err = str(res.get("error") or "")
                ok = bool(res.get("ok"))
                records.append(
                    {
                        "radius": radius,
                        "bearing_deg": bearing,
                        "x": x,
                        "y": y,
                        "surface": surface,
                        "z": z,
                        "ok": ok,
                        "loaded": res.get("loaded"),
                        "kind": "" if ok else _classify(err),
                        "error": err[:200],
                    }
                )
                print(f"[calib]   -> ok={ok} kind={records[-1]['kind']} {err[:80]}", flush=True)
                if ok:
                    z_floor = z  # 目前可达的最低 z；继续加深找边界
                    z -= Z_STEP
                    dump_r = min(radius, 5.4)
                    dx = round(dump_r * math.cos(math.radians(DUMP_BEARING_DEG)), 3)
                    dy = round(dump_r * math.sin(math.radians(DUMP_BEARING_DEG)), 3)
                    dump = api.dump_soil(dump_x_m=dx, dump_y_m=dy, dump_z_m=3.5)
                    records.append(
                        {
                            "radius": radius,
                            "bearing_deg": DUMP_BEARING_DEG,
                            "x": dx,
                            "y": dy,
                            "surface": None,
                            "z": 3.5,
                            "ok": bool(dump.get("ok")),
                            "loaded": None,
                            "kind": "dump",
                            "error": str(dump.get("error") or "")[:200],
                        }
                    )
                    if not dump.get("ok"):
                        api.release_effector()
                else:
                    kind = records[-1]["kind"]
                    if kind == "stall":
                        # 卡滞：当前 z 不可达 → 上边界外；抬高 z 找边界
                        if z_floor is not None:
                            break  # 已经有可达 z，边界 = 最后一个 ok
                        z += Z_STEP
                        continue
                    if kind == "unproductive":
                        # 够得到但太浅没吃料 → 可达；继续加深
                        z_floor = z
                        z -= Z_STEP
                        continue
                    break  # 其它错误（如斗未空）——停下人工看
            per_radius[str(radius)] = z_floor
            print(f"[calib] r={radius:.1f} -> z_floor={z_floor}", flush=True)
        api.home()

    out = {"per_radius_z_floor": per_radius, "records": records}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== z_floor per radius ===")
    for k, v in per_radius.items():
        print(f"  r={k}: z_floor={v}")
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
