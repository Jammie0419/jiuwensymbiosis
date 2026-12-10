# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""AGX excavator brain-side agents and task-agnostic terrain primitives.

Layout:

- ``spatial_agent``: ReAct spatial decision (candidate menu, verify, plan/done/blocked)
- ``scene_agent``: semantic layer over the deterministic workface scan
- ``supervisor_agent``: failure attribution + recovery direction
- ``terrain_tools``: deterministic HeightGrid primitives (stats, slope, routes, …)

The deterministic executor still lives in ``api`` / ``work`` / ``work_ik``;
these modules never issue motion directly (except through the tools the spatial
agent calls).
"""

from jiuwen_agx.agx_excavator.brain import terrain_tools
from jiuwen_agx.agx_excavator.brain.scene_agent import run_scene_agent
from jiuwen_agx.agx_excavator.brain.spatial_agent import run_spatial_agent
from jiuwen_agx.agx_excavator.brain.supervisor_agent import run_diagnosis_agent

__all__ = [
    "terrain_tools",
    "run_scene_agent",
    "run_spatial_agent",
    "run_diagnosis_agent",
]
