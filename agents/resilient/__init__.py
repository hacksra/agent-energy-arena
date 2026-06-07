"""Resilient deterministic agent: solvent + power redundancy and recovery.

Importable as ``agents.resilient.agent``. Forked from ``agents.solvent`` to
fix the two floor-killers the seed-777 autopsy exposed:

  1. No N+1 baseload redundancy — a single ``plant_failure`` on the lone
     starter coal blacked out the whole grid ($4000/outage-hour).
  2. A death-spiral on negative treasury — the cash-lock froze every
     revenue build, so the city never climbed back out of debt.
"""
