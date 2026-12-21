"""Validated inputs for the three Day 35 claim tools."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class ClaimDetailsRequest(BaseModel):
    claim_id: str = Field(pattern=r"^CLM-\d{4}$")


class PolicyCoverageRequest(BaseModel):
    policy_number: str = Field(pattern=r"^POLICY-\d{4}$")
    incident_date: date
    damage_type: str = Field(min_length=1)


class RepairEstimateRequest(BaseModel):
    damage_type: str = Field(min_length=1)
    vehicle_type: Literal["sedan", "hatchback", "SUV"]
    severity: Literal["minor", "moderate", "major"]
