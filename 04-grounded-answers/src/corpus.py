"""Tiny MBSE corpus for grounded-answer demos.

Deliberately small: five hand-written artifacts, enough to produce
realistic retrieval and multi-artifact citation output without needing
anything external on disk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    artifact_type: str
    source: str
    project: str
    asil: Optional[str]
    text: str

    def as_metadata(self) -> dict:
        meta = {
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
            "source": self.source,
            "project": self.project,
        }
        if self.asil is not None:
            meta["asil"] = self.asil
        return meta


CORPUS: List[Artifact] = [
    Artifact(
        artifact_id="REQ-SAF-0012",
        artifact_type="requirement",
        source="DOORS / Airbag",
        project="airbag",
        asil="D",
        text=(
            "The driver airbag shall deploy within 30 milliseconds of a "
            "frontal crash signal exceeding 20 g longitudinal acceleration. "
            "The deployment command shall be issued by the Airbag Control "
            "Unit (ACU) over the dedicated squib line."
        ),
    ),
    Artifact(
        artifact_id="REQ-SAF-0045",
        artifact_type="requirement",
        source="DOORS / Airbag",
        project="airbag",
        asil="D",
        text=(
            "The Airbag Control Unit shall perform self-diagnosis every "
            "100 milliseconds. On detection of a squib circuit open or "
            "short, it shall illuminate the airbag warning lamp and log a "
            "diagnostic trouble code within 200 milliseconds."
        ),
    ),
    Artifact(
        artifact_id="REQ-ADAS-0101",
        artifact_type="requirement",
        source="DOORS / ALKS",
        project="alks",
        asil="C",
        text=(
            "The Automated Lane Keeping System shall maintain the vehicle "
            "within 20 centimetres of lane centre at speeds up to 60 km/h "
            "on roads with clearly visible lane markings. Driver override "
            "via steering torque above 3 Nm shall transition the function "
            "to Standby within 200 ms."
        ),
    ),
    Artifact(
        artifact_id="SYSML-AIRBAG-ACU",
        artifact_type="sysml-block",
        source="Cameo / Airbag Architecture",
        project="airbag",
        asil="D",
        text=(
            "SysML Block: Airbag Control Unit (ACU). Receives CrashSignal "
            "from the CrashSensor array over CAN. Commands DriverAirbag "
            "and PassengerAirbag actuators through squib drivers. Contains "
            "a SelfDiagnosticMonitor subcomponent and a FaultLogger."
        ),
    ),
    Artifact(
        artifact_id="ISO26262-4-7.4.2",
        artifact_type="standard",
        source="ISO 26262:2018 Part 4",
        project="cross-cutting",
        asil=None,
        text=(
            "Clause 7.4.2 Specification of technical safety requirements. "
            "The technical safety requirements shall be allocated to "
            "system elements consistent with the system architectural "
            "design, and shall be verified to be consistent with the "
            "functional safety requirements and the hazard analysis."
        ),
    ),
]


def artifact_by_id(artifact_id: str) -> Artifact:
    for a in CORPUS:
        if a.artifact_id == artifact_id:
            return a
    raise KeyError(f"No artifact with id={artifact_id!r}")
