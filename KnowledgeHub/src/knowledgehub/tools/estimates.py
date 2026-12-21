"""Calculate an indicative estimate using the fixed synthetic rate card."""

import json

from knowledgehub.config.settings import DATA_DIR
from knowledgehub.schemas.tools import RepairEstimateRequest


def calculate_repair_estimate(damage_type: str, vehicle_type: str, severity: str) -> dict:
    request = RepairEstimateRequest(
        damage_type=damage_type, vehicle_type=vehicle_type, severity=severity
    )
    rate_card = json.loads((DATA_DIR / "synthetic_db/rate_card.json").read_text(encoding="utf-8"))
    damage = rate_card["damage_types"].get(request.damage_type)
    if damage is None:
        return {"ok": False, "error_code": "DAMAGE_TYPE_NOT_FOUND"}

    line_items = []
    parts_total = 0.0
    for part, amount in damage["parts"].items():
        line_items.append({"item": part, "amount": round(float(amount), 2)})
        parts_total += float(amount)

    labour_hours = float(damage["labour_hours"])
    labour_rate = float(rate_card["labour_rate_per_hour"][request.vehicle_type])
    labour_total = labour_hours * labour_rate
    multiplier = float(rate_card["severity_multiplier"][request.severity])
    before_tax = (parts_total + labour_total) * multiplier
    tax = before_tax * float(rate_card["tax_rate"])
    total = before_tax + tax

    line_items.extend([
        {"item": "labour", "hours": labour_hours, "rate_per_hour": labour_rate,
         "amount": round(labour_total, 2)},
        {"item": f"severity adjustment ({request.severity})", "multiplier": multiplier,
         "amount": round(before_tax - parts_total - labour_total, 2)},
        {"item": "tax", "rate": rate_card["tax_rate"], "amount": round(tax, 2)},
    ])
    return {
        "ok": True,
        "damage_type": request.damage_type,
        "vehicle_type": request.vehicle_type,
        "severity": request.severity,
        "line_items": line_items,
        "parts_total": round(parts_total, 2),
        "labour_total": round(labour_total, 2),
        "tax": round(tax, 2),
        "total": round(total, 2),
        "currency": rate_card["currency"],
        "assumptions": rate_card["calculation_note"],
    }
