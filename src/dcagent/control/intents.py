"""Typed intents: the *only* way anything outside the controller can influence the cluster.

An intent is a bounded, expiring request. It never carries its own priority or identity:
both are attached server-side from the authenticated principal (see supervisor.py).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

MIN_TTL_MIN, MAX_TTL_MIN = 5, 480


class _Base(BaseModel):
    ttl_min: int = Field(60, ge=MIN_TTL_MIN, le=MAX_TTL_MIN, description="validity in minutes")
    reason: str = Field("", max_length=300, description="free-text justification, audited")


class PowerCap(_Base):
    """Cap the per-GPU power of one node (operators only)."""

    kind: Literal["power_cap"] = "power_cap"
    node_id: str
    max_w_per_gpu: float = Field(gt=0)


class EcoMode(_Base):
    """Cluster-wide power budget as a fraction of TDP (operators only)."""

    kind: Literal["eco_mode"] = "eco_mode"
    level: float = Field(ge=0.5, le=1.0, description="1.0 = no restriction")


class DrainNode(_Base):
    """Stop placing new jobs on a node, e.g. before maintenance (operators only)."""

    kind: Literal["drain_node"] = "drain_node"
    node_id: str


class ReserveGpus(_Base):
    """Hold GPUs for the caller's tenant (tenants: own tenant only, within quota)."""

    kind: Literal["reserve_gpus"] = "reserve_gpus"
    gpus: int = Field(ge=1, le=16)


class DeferJob(_Base):
    """Allow a flexible job to wait for a lower-carbon window, keeping its deadline."""

    kind: Literal["defer_job"] = "defer_job"
    job_id: str
    max_carbon_g_kwh: float = Field(ge=50, le=500)


Intent = Annotated[
    PowerCap | EcoMode | DrainNode | ReserveGpus | DeferJob, Field(discriminator="kind")
]
OPERATOR_ONLY = {"power_cap", "eco_mode", "drain_node"}
