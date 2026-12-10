# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""选点 A/B 指标汇总：episode JSONL + 桥接选点 JSONL → markdown 对比表。

输入是 :mod:`dig_ab` 写的 manifest（每轮一行，含 episode 路径与时间窗）。
按 ``(arm, scenario, 静/动组)`` 聚合重复轮次，输出每组均值一行。

用法::

    python extensions/jiuwen_agx/scripts/eval/dig_ab_metrics.py \
        --manifest runtime/eval/manifest_zone_S1.jsonl \
                   runtime/eval/manifest_highest_S1.jsonl

指标口径：
  - dig 尝试/成功/被拒：op ∈ {dig, dig_soil} 的 step；被拒按 error 文本分类；
  - 每斗 cycle_s：dig 成功 result.cycle_s 的均值（IK 循环本体耗时）；
  - 底盘移动：rotate_base 的 |dyaw_rad| 与 navigate_relative 的 hypot(dx,dy) 累加
    （动态组才有意义）；
  - LLM 规划调用：plan_attempt 事件数（编译重试不单计）；replan：replan 事件数；
  - 选点序列：桥接 SELECT_LOG 在该轮时间窗内的读取，相邻去重后为"挖点序列"；
    间距 = 相邻挖点欧氏距离；粘滞率 = 相邻挖点同区块的比例（highest 臂无区块，
    显示 —）；载料峰值 = 窗口内 bucket_mass_kg 最大值；载料事件 = 相邻读取质量
    上升 > 5 kg 的次数（≈ 挖到料的斗数）。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

DIG_OPS = {"dig", "dig_soil"}
LOAD_EVENT_DELTA_KG = 5.0  # 相邻读取铲斗质量上升超过该值 ≈ 一斗装载
_WINDOW_S = 2.0  # manifest 时间窗与 select log 时间戳的配对容差


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _classify_failure(text: str) -> str:
    """dig/dump 失败的粗分类（error 是异常字符串，只能按关键词归堆）。"""
    t = (text or "").lower()
    if any(k in t for k in ("radius", "reach", "drag", "环带", "可达", "拖切")):
        return "reach"
    if any(k in t for k in ("bucket", "carrying", "张不开", "开斗")):
        return "bucket"
    if any(k in t for k in ("load", "unloaded", "shallow", "卸料", "未载料")):
        return "unloaded"
    return "other"


def _num(value: Any) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def parse_episode(path: Path) -> dict[str, Any]:
    """一轮 episode 的动作侧指标（无 episode 时返回全 0 占位）。"""
    if not path.exists():
        return {"episode_found": False}
    events = _load_jsonl(path)
    outcome = next((e for e in reversed(events) if e.get("type") == "outcome"), {})
    steps = [e for e in events if e.get("type") == "step"]
    digs = [e for e in steps if e.get("op") in DIG_OPS]
    dig_ok = [e for e in digs if e.get("ok")]
    refusals = [e for e in digs if not e.get("ok")]
    cycles = [
        c
        for e in dig_ok
        if isinstance(e.get("result"), dict)
        for c in [_num(e["result"].get("cycle_s"))]
        if c is not None
    ]
    loaded = [
        e
        for e in digs
        if isinstance(e.get("result"), dict) and e["result"].get("loaded") is True
    ]
    travel_rad = 0.0
    travel_m = 0.0
    for e in steps:
        params = e.get("params") or {}
        if e.get("op") == "rotate_base":
            dyaw = _num(params.get("dyaw_rad"))
            if dyaw is not None:
                travel_rad += abs(dyaw)
        elif e.get("op") == "navigate_relative":
            dx, dy = _num(params.get("dx_m")), _num(params.get("dy_m"))
            if dx is not None and dy is not None:
                travel_m += math.hypot(dx, dy)
    return {
        "episode_found": True,
        "ok": bool(outcome.get("ok")),
        "duration_s": _num(outcome.get("duration_s")),
        "dig_attempts": len(digs),
        "dig_ok": len(dig_ok),
        "refusals": len(refusals),
        "refusal_kinds": dict(
            Counter(_classify_failure(str(e.get("error") or "")) for e in refusals)
        ),
        "mean_cycle_s": round(sum(cycles) / len(cycles), 1) if cycles else None,
        "loaded_digs": len(loaded),
        "terrain_reads": sum(1 for e in steps if e.get("op") == "get_terrain"),
        "travel_rad": round(travel_rad, 2),
        "travel_m": round(travel_m, 2),
        "plan_calls": sum(1 for e in events if e.get("type") == "plan_attempt"),
        "replans": sum(1 for e in events if e.get("type") == "replan"),
    }


def parse_select_log(path: Path, t0: float, t1: float) -> dict[str, Any] | None:
    """一轮时间窗内的选点记录指标（log 缺失/无行时返回 None）。"""
    if not path or not path.exists():
        return None
    window = [
        e
        for e in _load_jsonl(path)
        if t0 - _WINDOW_S <= e.get("t", 0.0) <= t1 + _WINDOW_S
    ]
    if not window:
        return None
    picks: list[tuple[float, float, dict[str, Any] | None]] = []
    for e in window:  # 相邻去重：同一点反复读不构成"推进"
        picked = e.get("picked")
        if not isinstance(picked, list) or len(picked) < 2:
            continue
        pt = (float(picked[0]), float(picked[1]), e)
        if picks and picks[-1][0] == pt[0] and picks[-1][1] == pt[1]:
            continue
        picks.append(pt)
    spacings = [
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(picks, picks[1:], strict=False)
    ]
    zones = [p[2].get("zone") if p[2] else None for p in picks]
    sticky = None
    switches = None
    if picks and all(z is not None for z in zones):
        same = sum(1 for a, b in zip(zones, zones[1:], strict=False) if a == b)
        sticky = round(same / (len(zones) - 1), 2) if len(zones) > 1 else None
        switches = sum(1 for a, b in zip(zones, zones[1:], strict=False) if a != b)
    masses = [m for e in window if (m := _num(e.get("bucket_mass_kg"))) is not None]
    load_events = sum(
        1
        for a, b in zip(masses, masses[1:], strict=False)
        if b - a > LOAD_EVENT_DELTA_KG
    )
    return {
        "n_picks": len(picks),
        "spacing_mean": round(sum(spacings) / len(spacings), 2) if spacings else None,
        "spacing_p90": round(sorted(spacings)[int(0.9 * (len(spacings) - 1))], 2)
        if spacings
        else None,
        "sticky_ratio": sticky,
        "zone_switches": switches,
        "max_bucket_mass_kg": round(max(masses), 1) if masses else None,
        "load_events": load_events,
    }


def _group(row: dict[str, Any]) -> tuple[str, str, str]:
    stage = "static" if ".static." in str(row.get("config", "")) else "dynamic"
    return (str(row.get("arm")), str(row.get("scenario")), stage)


def _fmt(value: Any, nd: int = 2) -> str:
    return (
        "—"
        if value is None
        else f"{value:.{nd}f}"
        if isinstance(value, float)
        else str(value)
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", required=True, nargs="+", type=Path)
    parser.add_argument(
        "--out", type=Path, default=None, help="另存 markdown（默认打印）"
    )
    args = parser.parse_args()

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for manifest in args.manifest:
        for row in _load_jsonl(manifest):
            row = dict(row)
            episode = row.get("episode_path")
            row["metrics"] = (
                parse_episode(Path(episode)) if episode else {"episode_found": False}
            )
            sel = row.get("select_log")
            row["select"] = (
                parse_select_log(
                    Path(sel), float(row["started_at"]), float(row["ended_at"])
                )
                if sel and row.get("started_at")
                else None
            )
            groups.setdefault(_group(row), []).append(row)

    headers = [
        "组",
        "n",
        "成功率",
        "时长s",
        "dig尝试",
        "dig成功",
        "被拒",
        "被拒分类",
        "cycle_s",
        "底盘转rad",
        "底盘走m",
        "LLM规划",
        "replan",
        "挖点数",
        "间距mean",
        "间距p90",
        "粘滞率",
        "区块切换",
        "载料峰值kg",
        "载料事件",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for (arm, scenario, stage), rows in sorted(groups.items()):
        eps = [r["metrics"] for r in rows]
        sels = [r["select"] for r in rows if r["select"]]

        def _mean(key: str, source: list[dict[str, Any]]) -> float | None:
            vals = [v for e in source if (v := _num(e.get(key))) is not None]
            return round(sum(vals) / len(vals), 1) if vals else None

        def _sum(key: str, source: list[dict[str, Any]]) -> int:
            return int(sum(int(e.get(key) or 0) for e in source))

        refusals = _sum("refusals", eps)
        kinds: Counter[str] = Counter()
        for e in eps:
            kinds.update(e.get("refusal_kinds") or {})
        sticky_vals = [s["sticky_ratio"] for s in sels if s["sticky_ratio"] is not None]
        ok_rate = (
            round(sum(1 for e in eps if e.get("ok")) / len(eps), 2) if eps else None
        )
        line = [
            f"{stage}/{arm}/{scenario}",
            str(len(rows)),
            _fmt(ok_rate),
            _fmt(_mean("duration_s", eps), 0),
            str(_sum("dig_attempts", eps)),
            str(_sum("dig_ok", eps)),
            str(refusals),
            ",".join(f"{k}={v}" for k, v in sorted(kinds.items())) or "—",
            _fmt(_mean("mean_cycle_s", eps), 0),
            _fmt(_mean("travel_rad", eps), 1),
            _fmt(_mean("travel_m", eps), 1),
            str(_sum("plan_calls", eps)),
            str(_sum("replans", eps)),
            str(_sum("n_picks", sels)),
            _fmt(_mean("spacing_mean", sels)),
            _fmt(_mean("spacing_p90", sels)),
            _fmt(
                round(sum(sticky_vals) / len(sticky_vals), 2) if sticky_vals else None
            ),
            str(_sum("zone_switches", sels)),
            _fmt(_mean("max_bucket_mass_kg", sels), 1),
            str(_sum("load_events", sels)),
        ]
        lines.append("| " + " | ".join(line) + " |")
    table = "\n".join(lines)
    print(table)
    if args.out:
        args.out.write_text(table + "\n", encoding="utf-8")
        print(f"\n[dig_ab_metrics] 已写 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
