# -*- coding: utf-8 -*-
"""方位可达性扫描：固定半径与入土高度，每 30° 方位试挖一次，量可挖扇区边界。

2026-11-20 标定的意外发现：侧向/后方（90°-270°）连空中 z=+0.75 都 entry
卡滞（误差恒定 ~0.15-0.2 m = 关节限位的径向短缺）——215F 的可挖扇区不是
全向的。本脚本在 r=5.2、z=0.0（平地第一层）上每 30° 扫一圈，找出扇区边界；
成功点照常卸料（固定 +X 方向）。

产出 runtime/eval/bearing_sweep.json：{bearing, ok, stall_error} 列表 +
可行扇区 [lo, hi]（跨度最大的连续 ok 区段）。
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

RADIUS = 5.2
Z = 0.0
DUMP_RADIUS = 5.4
DUMP_BEARING = 0.0  # +X 方向（前扇区内，与扫描点错开）


def _stall_error(error: str) -> float | None:
    match = re.search(r"停在 ([\d.]+) m", error)
    return float(match.group(1)) if match else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--radius", type=float, default=RADIUS)
    parser.add_argument("--z", type=float, default=Z)
    parser.add_argument("--out", default="extensions/jiuwen_agx/runtime/eval/bearing_sweep.json")
    args = parser.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    adapter = str(raw.get("adapter") or "agx_excavator")
    session = discover_adapter_builders()[adapter].from_yaml(args.config)

    records: list[dict] = []
    with session:
        api = session.api
        for bearing in range(0, 360, 30):
            x = round(args.radius * math.cos(math.radians(bearing)), 3)
            y = round(args.radius * math.sin(math.radians(bearing)), 3)
            res = api.dig_soil(dig_x_m=x, dig_y_m=y, dig_z_m=args.z)
            err = str(res.get("error") or "")
            ok = bool(res.get("ok"))
            records.append(
                {
                    "bearing_deg": bearing,
                    "x": x,
                    "y": y,
                    "z": args.z,
                    "ok": ok,
                    "stall_error_m": None if ok else _stall_error(err),
                    "error": err[:160],
                }
            )
            print(
                f"[sweep] b={bearing:3d}° ({x},{y}) ok={ok} "
                f"stall={records[-1]['stall_error_m']} {err[:60]}",
                flush=True,
            )
            if ok:
                dx = round(DUMP_RADIUS * math.cos(math.radians(DUMP_BEARING)), 3)
                dy = round(DUMP_RADIUS * math.sin(math.radians(DUMP_BEARING)), 3)
                dump = api.dump_soil(dump_x_m=dx, dump_y_m=dy, dump_z_m=3.5)
                if not dump.get("ok"):
                    print(f"[sweep]   dump failed: {str(dump.get('error'))[:80]}", flush=True)
                    api.release_effector()
        api.home()

    oks = [r["bearing_deg"] for r in records if r["ok"]]
    # 可行扇区 = 跨度最大的连续 ok 区段（环形）
    sector: list[float] | None = None
    if oks:
        best_lo, best_hi, cur_lo, prev = oks[0], oks[0], oks[0], oks[0]
        for b in oks[1:] + [oks[0] + 360]:
            if b - prev <= 30:  # 连续（允许 30° 步进的相邻）
                prev = b
                continue
            if prev - cur_lo > best_hi - best_lo:
                best_lo, best_hi = cur_lo, prev
            cur_lo, prev = b, b
        sector = [best_lo, best_hi]

    out = {"radius": args.radius, "z": args.z, "records": records, "sector_deg": sector}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== sector_deg = {sector} ===")
    for r in records:
        mark = "OK " if r["ok"] else "X  "
        print(f"  {mark} b={r['bearing_deg']:3d}° stall={r['stall_error_m']}")
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
