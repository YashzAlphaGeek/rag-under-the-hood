"""Synthetic MBSE / requirements corpus.

Deliberately small, hand-written, and *not* tied to any real customer
artifact. The point is to look and feel like the kind of text that lives
in DOORS, Cameo, ARXML files, and ASPICE/ISO 26262 documentation - so the
retrieval behavior is meaningful, not a toy demo.

Each artifact has:
    - artifact_id      unique, human-readable, suitable for citation
    - artifact_type    requirement | sysml-block | arxml-swc | standard
    - source           human-readable origin, e.g. "DOORS / Airbag"
    - project          airbag | alks | infotainment | powertrain | cross-cutting
    - asil             ASIL-A..D, QM, or None (for standards)
    - text             the body a semantic retriever should match against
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
        """Metadata payload for ChromaDB.

        ChromaDB rejects None values in metadata, so we drop the ASIL key
        entirely for artifacts where it doesn't apply (standards, etc.).
        """
        meta = {
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
            "source": self.source,
            "project": self.project,
        }
        if self.asil is not None:
            meta["asil"] = self.asil
        return meta


MBSE_CORPUS: List[Artifact] = [
    # ---------- Requirements (DOORS / CodeBeamer style) ----------
    Artifact(
        artifact_id="REQ-SAF-0012",
        artifact_type="requirement",
        source="DOORS / Airbag",
        project="airbag",
        asil="D",
        text=(
            "The driver airbag shall deploy within 30 milliseconds of "
            "a frontal crash signal exceeding 20 g longitudinal "
            "acceleration. The deployment command shall be issued by "
            "the Airbag Control Unit (ACU) over the dedicated squib line."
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
            "short, it shall illuminate the airbag warning lamp and "
            "log a DTC within 200 milliseconds."
        ),
    ),
    Artifact(
        artifact_id="REQ-ADAS-0101",
        artifact_type="requirement",
        source="DOORS / ALKS",
        project="alks",
        asil="C",
        text=(
            "The Automated Lane Keeping System shall maintain the "
            "vehicle within 20 centimetres of lane centre at speeds up "
            "to 60 km/h on roads with clearly visible lane markings. "
            "Driver override via steering torque above 3 Nm shall "
            "transition the function to Standby within 200 ms."
        ),
    ),
    Artifact(
        artifact_id="REQ-PWR-0033",
        artifact_type="requirement",
        source="DOORS / Powertrain",
        project="powertrain",
        asil="B",
        text=(
            "Automatic transmission gear state transitions shall "
            "complete within 400 milliseconds under all defined load "
            "and temperature conditions. The current gear state shall "
            "be published on the vehicle bus at 20 Hz."
        ),
    ),
    Artifact(
        artifact_id="REQ-INF-0007",
        artifact_type="requirement",
        source="CodeBeamer / Infotainment",
        project="infotainment",
        asil="QM",
        text=(
            "The infotainment head unit shall pair with a previously "
            "known mobile device via Bluetooth 5.2 within 5 seconds "
            "of ignition on. First-time pairing shall complete within "
            "15 seconds with user confirmation."
        ),
    ),

    # ---------- SysML / Cameo model elements ----------
    Artifact(
        artifact_id="SYSML-AIRBAG-ACU",
        artifact_type="sysml-block",
        source="Cameo / Airbag Architecture",
        project="airbag",
        asil="D",
        text=(
            "SysML Block: Airbag Control Unit (ACU). Receives "
            "CrashSignal from the CrashSensor array over a dedicated "
            "CAN segment. Commands DriverAirbag and PassengerAirbag "
            "actuators through squib drivers. Contains a "
            "SelfDiagnosticMonitor subcomponent and a FaultLogger that "
            "writes to the vehicle DTC store."
        ),
    ),
    Artifact(
        artifact_id="SYSML-LANE-CTRL",
        artifact_type="sysml-block",
        source="Cameo / ALKS Architecture",
        project="alks",
        asil="C",
        text=(
            "SysML Block: LaneCentringController. Consumes lane "
            "deviation measurements from the forward camera pipeline "
            "and commands SteeringTorqueRequest to the EPSController. "
            "State machine: Off, Standby, Active, DriverOverride. "
            "Transitions driven by driver torque and system health."
        ),
    ),

    # ---------- AUTOSAR software components ----------
    Artifact(
        artifact_id="ARXML-SWC-AIRBAG-DRV",
        artifact_type="arxml-swc",
        source="ARXML / Airbag",
        project="airbag",
        asil="D",
        text=(
            "AUTOSAR Software Component: AirbagDriver. Provides ports "
            "deployAirbag and selfTest. Requires ports crashSignal and "
            "powerStatus. Internal behavior is a 10 ms cyclic runnable "
            "that evaluates the crash signal and either arms, deploys, "
            "or stays idle. Safety classification ASIL D."
        ),
    ),
    Artifact(
        artifact_id="ARXML-SWC-LANE-MGR",
        artifact_type="arxml-swc",
        source="ARXML / ALKS",
        project="alks",
        asil="C",
        text=(
            "AUTOSAR Software Component: LaneKeepingManager. Provides "
            "ports laneStatus and overrideState. Requires ports "
            "cameraFrame, driverTorque, and vehicleSpeed. Hosts the "
            "state machine for Automated Lane Keeping and emits "
            "transition events to the vehicle logger."
        ),
    ),

    # ---------- Standards: ASPICE / ISO 26262 ----------
    Artifact(
        artifact_id="ASPICE-SYS.3",
        artifact_type="standard",
        source="Automotive SPICE v3.1",
        project="cross-cutting",
        asil=None,
        text=(
            "SYS.3 System Architectural Design. Purpose: establish a "
            "system architectural design and identify which system "
            "requirements are to be allocated to which elements of the "
            "architecture. Base practices include evaluating "
            "alternative architectures and documenting the rationale "
            "for the selected design."
        ),
    ),
    Artifact(
        artifact_id="ISO26262-4-7.4.2",
        artifact_type="standard",
        source="ISO 26262:2018 Part 4",
        project="cross-cutting",
        asil=None,
        text=(
            "Clause 7.4.2 Specification of technical safety "
            "requirements. The technical safety requirements shall be "
            "allocated to system elements consistent with the system "
            "architectural design, and shall be verified to be "
            "consistent with the functional safety requirements and "
            "the hazard analysis."
        ),
    ),
]


def artifact_by_id(artifact_id: str) -> Artifact:
    """Lookup helper used in tests and the CLI."""
    for a in MBSE_CORPUS:
        if a.artifact_id == artifact_id:
            return a
    raise KeyError(f"No artifact with id={artifact_id!r}")
