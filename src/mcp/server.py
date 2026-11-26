from __future__ import annotations

import hashlib
import json
from typing import Any

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("maintidoc")

# --- Données fictives de démonstration (mock) ---
MOCK_HISTORY: dict[str, list[dict[str, Any]]] = {
    "SAN-01": [
        {"date": "2026-10-12", "type": "maintenance_preventive", "summary": "Vérification ventilateurs et contrôleurs A/B."},
        {"date": "2026-11-04", "type": "alerte", "summary": "Voyant orange sur baie d'alimentation secondaire."},
    ],
    "PUMP-02": [
        {"date": "2026-09-20", "type": "intervention", "summary": "Remplacement joint d'étanchéité pompe A."},
    ],
}

MOCK_OPEN_TICKETS: dict[str, list[dict[str, Any]]] = {
    "SAN-01": [
        {"ticket_id": "TCK-101", "title": "Contrôle alimentation secondaire SAN-01", "status": "open"},
    ],
    "PUMP-02": [],
}

CREATED_TICKETS_BY_IDEMPOTENCY: dict[str, dict[str, Any]] = {}
VALID_APPROVAL_TOKENS: dict[str, str] = {}
ALLOWED_ROLES = {"technician", "lead_technician", "admin"}


def _check_role(user_role: str, write_action: bool = False) -> str | None:
    if user_role not in ALLOWED_ROLES:
        return f"Accès refusé : rôle '{user_role}' non autorisé."
    if write_action and user_role not in {"technician", "lead_technician", "admin"}:
        return f"Accès refusé : création de ticket interdite pour '{user_role}'."
    return None


def compute_ticket_payload_hash(equipment_id: str, title: str, description: str) -> str:
    raw = json.dumps(
        {"equipment_id": equipment_id.strip(), "title": title.strip(), "description": description.strip()},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def register_human_approval(equipment_id: str, title: str, description: str, approver: str = "tech_demo") -> str:
    """Enregistre une approbation humaine liée au contenu exact du ticket."""
    payload_hash = compute_ticket_payload_hash(equipment_id, title, description)
    token = hashlib.sha256(f"{approver}:{payload_hash}".encode("utf-8")).hexdigest()[:24]
    VALID_APPROVAL_TOKENS[token] = payload_hash
    return token


@mcp.tool()
def get_equipment_history(equipment_id: str, user_role: str = "technician") -> dict[str, Any]:
    """Consulte l'historique des interventions et alertes d'un équipement."""
    err = _check_role(user_role, write_action=False)
    if err:
        return {"ok": False, "error": err, "equipment_id": equipment_id}

    entries = MOCK_HISTORY.get(equipment_id, [])
    return {
        "ok": True,
        "equipment_id": equipment_id,
        "history": entries,
        "count": len(entries),
    }


@mcp.tool()
def get_open_tickets(equipment_id: str, user_role: str = "technician") -> dict[str, Any]:
    """Liste les tickets ouverts associés à un équipement."""
    err = _check_role(user_role, write_action=False)
    if err:
        return {"ok": False, "error": err, "equipment_id": equipment_id}

    tickets = MOCK_OPEN_TICKETS.get(equipment_id, [])
    return {
        "ok": True,
        "equipment_id": equipment_id,
        "open_tickets": tickets,
        "count": len(tickets),
    }


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    user_role: str = "technician",
) -> dict[str, Any]:
    """Crée un ticket après validation humaine explicite et contrôle d'idempotence."""
    err = _check_role(user_role, write_action=True)
    if err:
        return {"ok": False, "error": err, "status": "forbidden"}

    expected_hash = VALID_APPROVAL_TOKENS.get(approval_token)
    actual_hash = compute_ticket_payload_hash(equipment_id, title, description)

    if not approval_token or not expected_hash or expected_hash != actual_hash:
        return {
            "ok": False,
            "error": "Approbation humaine manquante, invalide ou non concordante avec le contenu du ticket.",
            "status": "approval_required",
        }

    idempotency_key = f"{approval_token}:{actual_hash}"
    if idempotency_key in CREATED_TICKETS_BY_IDEMPOTENCY:
        existing = CREATED_TICKETS_BY_IDEMPOTENCY[idempotency_key]
        return {
            "ok": True,
            "idempotent_replay": True,
            "ticket": existing,
        }

    new_ticket = {
        "ticket_id": f"TCK-{200 + len(CREATED_TICKETS_BY_IDEMPOTENCY) + 1}",
        "equipment_id": equipment_id.strip(),
        "title": title.strip(),
        "description": description.strip(),
        "status": "open",
        "approved_by_token": approval_token,
    }
    CREATED_TICKETS_BY_IDEMPOTENCY[idempotency_key] = new_ticket
    MOCK_OPEN_TICKETS.setdefault(equipment_id.strip(), []).append(
        {"ticket_id": new_ticket["ticket_id"], "title": new_ticket["title"], "status": "open"}
    )

    return {
        "ok": True,
        "idempotent_replay": False,
        "ticket": new_ticket,
    }


if __name__ == "__main__":
    mcp.run()
