"""Shift-handover note generator.

Turns the model outputs for one machine into a short plain-language note for the next
shift / supervisor. If an Anthropic API key is configured (env ANTHROPIC_API_KEY or
Streamlit secrets), an LLM writes the note grounded ONLY in the numbers passed to it;
otherwise a deterministic template is used, so the app works fully offline.
"""
from __future__ import annotations

import json
import os

from . import config

MODEL = "claude-haiku-5-5"

SYSTEM = (
    "You write shift-handover notes for a wire EDM machine shop in India. Use ONLY the facts in the JSON "
    "you are given; never invent numbers, parts or causes. Write for a machine operator: plain English, "
    "at most 120 words, start with the single most urgent action, then other actions, then one line on "
    "what is driving wear. Use rupees as given. No markdown headers."
)


def facts(machine_id: str, rep, job_risk: float | None = None) -> dict:
    return {
        "machine": machine_id,
        "health_index_out_of_100": round(rep.health_index),
        "remaining_cutting_hours": {config.COMPONENTS[k]["label"]: round(v, 1) for k, v in rep.rul.items()},
        "actions": [{k: a[k] for k in ("priority", "component", "due_in_cut_h", "action", "main_drivers",
                                       "cost_if_fails_inr", "cost_if_planned_inr")} for a in rep.actions],
        "top_wear_drivers": {config.COMPONENTS[k]["label"]: [d[0] for d in v[:2]] for k, v in rep.drivers.items()},
        "next_job_wire_break_risk": None if job_risk is None else round(job_risk, 2),
    }


def template_note(f: dict) -> str:
    lines = [f"{f['machine']} - health {f['health_index_out_of_100']}/100."]
    if f["actions"]:
        for a in f["actions"]:
            lines.append(f"{a['priority']}: {a['component']} due in ~{a['due_in_cut_h']:.0f} cutting h. "
                         f"{a['action']} (₹{a['cost_if_planned_inr']:,} planned vs ₹{a['cost_if_fails_inr']:,} "
                         f"if it fails).")
    else:
        lines.append("No maintenance due soon.")
    nxt = min(f["remaining_cutting_hours"], key=f["remaining_cutting_hours"].get)
    drv = f["top_wear_drivers"].get(nxt) or []
    if drv:
        lines.append(f"{nxt} wear is driven mainly by {', '.join(drv)}.")
    if f["next_job_wire_break_risk"] is not None:
        lines.append(f"Planned job wire-break risk: {f['next_job_wire_break_risk']:.0%}.")
    return " ".join(lines)


def _api_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # noqa: BLE001 - no secrets file
        return None


def handover_note(f: dict) -> tuple[str, str]:
    """Returns (note, source) where source is 'llm' or 'template'."""
    key = _api_key()
    if not key:
        return template_note(f), "template"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(model=MODEL, max_tokens=400, system=SYSTEM,
                                     messages=[{"role": "user", "content": json.dumps(f)}])
        return msg.content[0].text.strip(), "llm"
    except Exception as e:  # noqa: BLE001 - fall back, never break the app
        return template_note(f) + f"\n\n(LLM unavailable: {type(e).__name__})", "template"
