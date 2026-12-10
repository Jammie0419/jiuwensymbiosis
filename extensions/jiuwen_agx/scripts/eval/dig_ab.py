# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""选点 A/B 实验跑批：顺序执行 N 轮 run_task.py 并登记每轮产物。

桥接侧（AGX viewer 进程）决定选点方法与记录；每轮之前操作者负责：

  1. 设 ``JIUWEN_215F_SELECT=zone|highest``（臂）与
     ``JIUWEN_215F_SELECT_LOG=<jsonl 路径>``（S3 另加 ``JIUWEN_215F_NO_PILE=1``）；
  2. 重启桥接 —— 同时完成切换方法、恢复初始料堆、清粘滞指针三件事；
  3. 跑本脚本。agent 侧（config/query）两臂完全一致，唯一变量在桥接环境。

用法（静态组 zone 臂）::

    python extensions/jiuwen_agx/scripts/eval/dig_ab.py \
        --arm zone --scenario S1 --repeats 3 \
        --config extensions/jiuwen_agx/configs/agx_excavator/agx_excavator.215f.static.yaml \
        --select-log extensions/jiuwen_agx/runtime/eval/select_zone.jsonl

产物：``<out-dir>/manifest_<arm>_<scenario>.jsonl``，每轮一行（时间窗 + episode
路径），供 :mod:`dig_ab_metrics` 汇总。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
RUN_TASK = REPO_ROOT / "extensions" / "jiuwen_agx" / "scripts" / "run" / "run_task.py"
DEFAULT_EPISODE_DIR = REPO_ROOT / "extensions" / "jiuwen_agx" / "runtime" / "episodes"
DEFAULT_OUT_DIR = REPO_ROOT / "extensions" / "jiuwen_agx" / "runtime" / "eval"

# 场景 query 固定原文——两臂共用，改动即破坏可比性。
SCENARIOS: dict[str, str] = {
    "S1": "把面前的土堆挖三斗，倒到右边",
    "S2": "把面前的土堆连挖六斗，倒到右边",
    "S3": "在正前方平地挖两斗，倒到右边",  # 桥接需 JIUWEN_215F_NO_PILE=1
}


def _newest_episode(episode_dir: Path, since: float) -> Path | None:
    """本轮运行期间新出现的 episode 文件（mtime 窗口匹配，容差 2 s）。"""
    best: Path | None = None
    best_mtime = -1.0
    for path in episode_dir.glob("*.jsonl"):
        mtime = path.stat().st_mtime
        if mtime >= since - 2.0 and mtime > best_mtime:
            best, best_mtime = path, mtime
    return best


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--arm", required=True, choices=("zone", "highest"), help="实验臂标签"
    )
    parser.add_argument(
        "--scenario", required=True, choices=tuple(SCENARIOS), help="场景编号"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--config",
        required=True,
        help="215f.yaml（动态组）或 215f.static.yaml（静态组，max_replans=0）",
    )
    parser.add_argument(
        "--select-log",
        default="",
        help="桥接侧 JIUWEN_215F_SELECT_LOG 的同一路径，记进 manifest 供指标脚本配对",
    )
    parser.add_argument("--episode-dir", type=Path, default=DEFAULT_EPISODE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--pre-run-cmd",
        default="",
        help="每轮前执行的可选 shell 命令（如自动重启桥接的脚本）；空 = 手动重启",
    )
    args = parser.parse_args()

    query = SCENARIOS[args.scenario]
    out_path = args.out_dir / f"manifest_{args.arm}_{args.scenario}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[dig_ab] arm={args.arm} scenario={args.scenario} repeats={args.repeats}")
    print(f"[dig_ab] query: {query}")
    print(f"[dig_ab] manifest: {out_path}")

    rows: list[dict[str, object]] = []
    for repeat in range(1, args.repeats + 1):
        if args.pre_run_cmd:
            subprocess.run(args.pre_run_cmd, shell=True, check=False)
        else:
            input(
                f"[dig_ab] 第 {repeat}/{args.repeats} 轮：请先重启桥接"
                f"（SELECT={args.arm}），回车开始…"
            )
        started = time.time()
        proc = subprocess.run(
            [sys.executable, str(RUN_TASK), "--config", args.config, "--query", query],
            check=False,
        )
        ended = time.time()
        episode = _newest_episode(args.episode_dir, started)
        row: dict[str, object] = {
            "arm": args.arm,
            "scenario": args.scenario,
            "repeat": repeat,
            "query": query,
            "config": args.config,
            "select_log": args.select_log,
            "started_at": round(started, 3),
            "ended_at": round(ended, 3),
            "returncode": proc.returncode,
            "duration_s": round(ended - started, 1),
            "episode_path": str(episode) if episode else None,
        }
        rows.append(row)
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[dig_ab] 第 {repeat} 轮完成 rc={proc.returncode} "
            f"duration={row['duration_s']}s episode={episode.name if episode else None}"
        )

    print(f"[dig_ab] 全部完成，manifest 已写 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
