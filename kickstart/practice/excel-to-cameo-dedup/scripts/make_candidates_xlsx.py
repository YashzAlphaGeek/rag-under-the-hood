"""Generate data/new_candidates.xlsx from an inline authoritative list.

Run this when you want to change the sample candidates:

    python scripts/make_candidates_xlsx.py

The resulting xlsx is what check_candidates.py reads. The content here
is the source of truth - edit it, re-run this script, commit both.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "new_candidates.xlsx"

CANDIDATES = [
    {
        "candidate_id": "CAND-001",
        "project": "airbag",
        "author": "J.Smith",
        "text": (
            "The driver side airbag must deploy inside 30 ms of a "
            "frontal impact signal above 20 g from the crash sensor. "
            "ACU-A3 shall command the deployment."
        ),
    },
    {
        "candidate_id": "CAND-002",
        "project": "airbag",
        "author": "J.Smith",
        "text": (
            "ACU-A3 shall run a self-test every 100 ms. Log DTC-B1621 "
            "and switch on the AIRBAG lamp when a squib circuit is open "
            "or short within 200 ms."
        ),
    },
    {
        "candidate_id": "CAND-003",
        "project": "alks",
        "author": "M.Tan",
        "text": (
            "The ALKS function shall engage automatically above 90 km/h "
            "on highways with clear markings and perform lane changes "
            "based on driver turn signal input."
        ),
    },
    {
        "candidate_id": "CAND-004",
        "project": "airbag",
        "author": "M.Tan",
        "text": (
            "When the OCS detects that the front passenger seat is "
            "occupied by a child seat, the passenger airbag should be "
            "switched off and the PASS-OFF indicator illuminated."
        ),
    },
    {
        "candidate_id": "CAND-005",
        "project": "infotainment",
        "author": "P.Lee",
        "text": (
            "The head unit shall connect to a paired phone via Bluetooth "
            "within 5 seconds after the vehicle is started."
        ),
    },
    {
        "candidate_id": "CAND-006",
        "project": "hmi",
        "author": "P.Lee",
        "text": (
            "The driver dashboard shall render a tachometer reading with "
            "100 ms maximum refresh latency and resolution of 10 rpm."
        ),
    },
    {
        "candidate_id": "CAND-007",
        "project": "powertrain",
        "author": "R.Wang",
        "text": (
            "Transmission gear changes should finish in under 500 ms in "
            "all conditions. Publish GearState on CAN at 20 Hz."
        ),
    },
]


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(CANDIDATES).to_excel(OUT_PATH, index=False, engine="openpyxl")
    print(f"Wrote {len(CANDIDATES)} candidates to {OUT_PATH}")


if __name__ == "__main__":
    main()
