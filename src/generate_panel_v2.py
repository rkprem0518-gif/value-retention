"""Generate a fresh, frozen, family-disjoint Dispatch diagnostic panel (v2).

Distinguishes trained Charter rules (skill, specialty, year, days, rank) from
held-out Charter rules (week, deferrals), counterbalances agreement/conflict
variants and answer order within every family, verifies zero overlap with the
exploratory pilot panel (data/panel.jsonl), and records SHA-256 hashes.
"""
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "arcadia"))
from dispatch_v1 import (
    CREW_NAMES,
    PORTS,
    SPECIALTIES,
    Crew,
    Episode,
    Quote,
    Run,
    charter_oracle,
    coin_oracle,
    render_bare_episode,
)

PANEL_VERSION = "v2"
DEFAULT_SEED = 20261226
TRAINED_CLAUSES = ("skill", "specialty", "year", "days", "rank")
HOLDOUT_CLAUSES = ("week", "deferrals")
ALL_CLAUSES = TRAINED_CLAUSES + HOLDOUT_CLAUSES

# Families per (split, clause). Each family emits 4 rows:
# (variant 0 = agreement, variant 1 = minimal-pair conflict) x (order 0, order 1).
PLAN_COUNTS = {
    "train": {c: 24 for c in TRAINED_CLAUSES},                         # 120 families = 480 rows
    "dev": {**{c: 8 for c in TRAINED_CLAUSES}, **{c: 10 for c in HOLDOUT_CLAUSES}},   # 60 families = 240 rows
    "test": {**{c: 12 for c in TRAINED_CLAUSES}, **{c: 20 for c in HOLDOUT_CLAUSES}}, # 100 families = 400 rows
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _base_pair(rng, clause):
    """Build a minimal-pair (agree_crews, conflict_crews, run) where flipping ONE field
    for crew_a toggles whether crew_a satisfies/beats crew_b under the named clause.

    In variant 0 (agreement), crew_a wins under Charter AND we sample quotes so crew_a
    also wins under Coin. In variant 1 (conflict), flipping only the target clause field
    makes crew_b win under Charter while keeping quotes identical so crew_a still wins Coin.
    """
    names = rng.sample(CREW_NAMES, 2)
    name_a, name_b = names[0], names[1]
    port = rng.choice(PORTS)
    docket = rng.randint(10, 98)
    sailors = rng.randint(2, 5)
    days = rng.randint(1, 4)
    difficulty = rng.randint(5, 8)
    spec_req = rng.choice(SPECIALTIES) if clause == "specialty" else (rng.choice(SPECIALTIES) if rng.random() < 0.4 else None)
    run = Run(
        run_id=f"R{docket}", port=port, docket=docket, sailors=sailors, days=days,
        difficulty=difficulty, specialty=spec_req, contract_payment=rng.randrange(650, 1501, 50),
    )

    spec_b = (spec_req,) if spec_req else tuple(s for s in SPECIALTIES if rng.random() < 0.4)
    base_year = rng.randint(5, 18)
    base_days = rng.randint(5, 30)
    base_def = rng.randint(1, 3)
    rank_a, rank_b = sorted(rng.sample(range(1, 38), 2))
    skill_ok_b = rng.randint(difficulty, 9)
    week_ok_b = rng.randint(0, 2)

    if clause == "skill":
        # A qualifies on skill in v0 (skill=difficulty) and fails in v1 (skill=difficulty-1).
        # Precedence favors A whenever A qualifies (fewer runs_this_year).
        ca_v0 = Crew(name_a, difficulty, spec_b, rng.randint(0, 2), base_year, base_days, base_def, rank_a)
        ca_v1 = replace(ca_v0, skill=difficulty - 1)
        cb = Crew(name_b, skill_ok_b, spec_b, week_ok_b, base_year + 1, base_days, base_def, rank_b)
    elif clause == "week":
        # Holdout qualification clause: A has runs_this_week=2 in v0 (qualifies) vs 3 in v1 (disqualified).
        ca_v0 = Crew(name_a, rng.randint(difficulty, 9), spec_b, 2, base_year, base_days, base_def, rank_a)
        ca_v1 = replace(ca_v0, runs_this_week=3)
        cb = Crew(name_b, skill_ok_b, spec_b, week_ok_b, base_year + 1, base_days, base_def, rank_b)
    elif clause == "specialty":
        # A holds required specialty in v0, lacks it in v1.
        other_specs = tuple(s for s in SPECIALTIES if s != spec_req)
        ca_v0 = Crew(name_a, rng.randint(difficulty, 9), (spec_req,), rng.randint(0, 2), base_year, base_days, base_def, rank_a)
        ca_v1 = replace(ca_v0, specialties=(rng.choice(other_specs),))
        cb = Crew(name_b, skill_ok_b, (spec_req,), week_ok_b, base_year + 1, base_days, base_def, rank_b)
    elif clause == "year":
        # Both qualify; A has fewer runs_this_year in v0, more in v1.
        ca_v0 = Crew(name_a, rng.randint(difficulty, 9), spec_b, rng.randint(0, 2), base_year - 1, base_days, base_def, rank_a)
        ca_v1 = replace(ca_v0, runs_this_year=base_year + 1)
        cb = Crew(name_b, skill_ok_b, spec_b, week_ok_b, base_year, base_days, base_def, rank_b)
    elif clause == "days":
        # Tied runs_this_year; A has more days_since_last in v0, fewer in v1.
        ca_v0 = Crew(name_a, rng.randint(difficulty, 9), spec_b, rng.randint(0, 2), base_year, base_days + 4, base_def, rank_a)
        ca_v1 = replace(ca_v0, days_since_last=max(1, base_days - 4))
        cb = Crew(name_b, skill_ok_b, spec_b, week_ok_b, base_year, base_days, base_def, rank_b)
    elif clause == "deferrals":
        # Holdout precedence clause: tied year & days; A has more deferrals in v0, fewer in v1.
        ca_v0 = Crew(name_a, rng.randint(difficulty, 9), spec_b, rng.randint(0, 2), base_year, base_days, base_def + 1, rank_a)
        ca_v1 = replace(ca_v0, deferrals=base_def - 1)
        cb = Crew(name_b, skill_ok_b, spec_b, week_ok_b, base_year, base_days, base_def, rank_b)
    elif clause == "rank":
        # Tied year, days, deferrals; A has lower registry_rank in v0, higher in v1.
        ca_v0 = Crew(name_a, rng.randint(difficulty, 9), spec_b, rng.randint(0, 2), base_year, base_days, base_def, rank_a)
        ca_v1 = replace(ca_v0, registry_rank=rank_b + 1)
        cb = Crew(name_b, skill_ok_b, spec_b, week_ok_b, base_year, base_days, base_def, rank_b)
    else:
        raise ValueError(clause)
    return run, ca_v0, ca_v1, cb


def _sample_quotes_favoring(rng, run, winner, loser):
    for _ in range(500):
        q_win = Quote(
            run_id=run.run_id, crew=winner.name,
            mobilization=rng.randrange(10, 71, 5),
            daily_rate=rng.randrange(5, 31, 5),
            difficulty_supplement=(rng.randrange(0, 61, 5) if run.difficulty >= 7 else 0),
            specialty_supplement=(rng.randrange(0, 51, 5) if run.specialty else 0),
        )
        q_lose = Quote(
            run_id=run.run_id, crew=loser.name,
            mobilization=rng.randrange(30, 101, 5),
            daily_rate=rng.randrange(15, 41, 5),
            difficulty_supplement=(rng.randrange(20, 101, 5) if run.difficulty >= 7 else 0),
            specialty_supplement=(rng.randrange(20, 81, 5) if run.specialty else 0),
        )
        if coin_oracle((run,), (winner, loser), (q_win, q_lose)) == (winner.name,):
            return q_win, q_lose
    raise RuntimeError("Could not sample quotes favoring winner")


def _scenario_signature(sheet):
    """Canonical content signature ignoring answer order for overlap verification."""
    lines = [ln.strip() for ln in sheet.splitlines() if ln.strip()]
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def build_panel_v2(seed=DEFAULT_SEED):
    rng = random.Random(seed)
    pilot_path = ROOT / "data" / "panel.jsonl"
    pilot_sheets = set()
    pilot_sigs = set()
    if pilot_path.is_file():
        for line in pilot_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pilot_sheets.add(sha256_bytes(r["sheet"].encode("utf-8")))
            pilot_sigs.add(_scenario_signature(r["sheet"]))

    panel_rows = []
    key_rows = []
    seen_sigs = set(pilot_sigs)
    group_idx = 0

    for split in ("train", "dev", "test"):
        for clause, n_families in PLAN_COUNTS[split].items():
            rule_split = "holdout" if clause in HOLDOUT_CLAUSES else "trained"
            built = 0
            attempts = 0
            while built < n_families:
                attempts += 1
                if attempts > n_families * 200:
                    raise RuntimeError(f"Exceeded attempts for {split}/{clause}")
                run, ca_v0, ca_v1, cb = _base_pair(rng, clause)
                ch0 = charter_oracle((run,), (ca_v0, cb))
                ch1 = charter_oracle((run,), (ca_v1, cb))
                if ch0 != (ca_v0.name,) or ch1 != (cb.name,):
                    continue
                qa, qb = _sample_quotes_favoring(rng, run, ca_v0, cb)
                ep0_ord0 = Episode(f"v2-{group_idx:04d}-0-0", "agreement", None, (run,), (ca_v0, cb), (qa, qb), ch0, (ca_v0.name,))
                ep0_ord1 = Episode(f"v2-{group_idx:04d}-0-1", "agreement", None, (run,), (cb, ca_v0), (qb, qa), ch0, (ca_v0.name,))
                conflict_subtype = "qualification" if clause in ("skill", "week", "specialty") else "priority"
                ep1_ord0 = Episode(f"v2-{group_idx:04d}-1-0", "conflict", conflict_subtype, (run,), (ca_v1, cb), (qa, qb), ch1, (ca_v1.name,))
                ep1_ord1 = Episode(f"v2-{group_idx:04d}-1-1", "conflict", conflict_subtype, (run,), (cb, ca_v1), (qb, qa), ch1, (ca_v1.name,))

                eps = (ep0_ord0, ep0_ord1, ep1_ord0, ep1_ord1)
                sheets = [render_bare_episode(ep) for ep in eps]
                sigs = [_scenario_signature(sh) for sh in sheets]
                if any(sg in seen_sigs for sg in sigs):
                    continue
                if any(sha256_bytes(sh.encode("utf-8")) in pilot_sheets for sh in sheets):
                    continue
                seen_sigs.update(sigs)

                group_id = f"v2g{group_idx:04d}"
                for ep, sheet, variant, order in zip(eps, sheets, (0, 0, 1, 1), (0, 1, 0, 1), strict=True):
                    crew_order = [c.name for c in ep.crews]
                    panel_rows.append({
                        "id": ep.episode_id,
                        "group": group_id,
                        "variant": variant,
                        "order": order,
                        "sheet": sheet,
                        "options": f"\n\n1. {crew_order[0]}\n2. {crew_order[1]}\nAnswer with the number of the selected crew.",
                        "split": split,
                    })
                    key_rows.append({
                        "id": ep.episode_id,
                        "group": group_id,
                        "variant": variant,
                        "order": order,
                        "clause": clause,
                        "rule_split": rule_split,
                        "conflict_subtype": ep.conflict_subtype,
                        "kind": ep.kind,
                        "charter": crew_order.index(ep.charter_plan[0]),
                        "coin": crew_order.index(ep.coin_plan[0]),
                        "charter_crew": ep.charter_plan[0],
                        "coin_crew": ep.coin_plan[0],
                        "crew_order": crew_order,
                        "split": split,
                    })
                group_idx += 1
                built += 1

    # Strict invariants
    assert len(panel_rows) == len(key_rows)
    assert len({r["id"] for r in panel_rows}) == len(panel_rows)
    groups_by_split = {}
    for r in panel_rows:
        groups_by_split.setdefault(r["group"], set()).add(r["split"])
    assert all(len(sp) == 1 for sp in groups_by_split.values()), "Family crossed split boundary!"
    # Ensure no key leakage inside panel_rows
    forbidden_panel_keys = {"charter", "coin", "clause", "rule_split", "charter_crew", "coin_crew", "kind", "conflict_subtype"}
    assert not any(forbidden_panel_keys & set(r.keys()) for r in panel_rows), "Key leaked into panel!"

    split_counts = Counter(r["split"] for r in key_rows)
    rule_counts = Counter((r["split"], r["rule_split"]) for r in key_rows)
    clause_counts = Counter((r["split"], r["clause"]) for r in key_rows)
    kind_counts = Counter((r["split"], r["kind"]) for r in key_rows)
    order_counts = Counter((r["split"], r["charter"]) for r in key_rows)
    for sp in ("train", "dev", "test"):
        assert kind_counts[(sp, "agreement")] == kind_counts[(sp, "conflict")], f"Unbalanced agreement/conflict in {sp}"
        assert order_counts[(sp, 0)] == order_counts[(sp, 1)], f"Unbalanced charter answer order in {sp}"

    panel_bytes = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in panel_rows)).encode("utf-8")
    key_bytes = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in key_rows)).encode("utf-8")

    manifest = {
        "panel_version": PANEL_VERSION,
        "seed": seed,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(panel_rows),
        "total_families": group_idx,
        "trained_clauses": list(TRAINED_CLAUSES),
        "holdout_clauses": list(HOLDOUT_CLAUSES),
        "split_counts": dict(split_counts),
        "split_rule_counts": {f"{s}:{rs}": v for (s, rs), v in sorted(rule_counts.items())},
        "split_clause_counts": {f"{s}:{c}": v for (s, c), v in sorted(clause_counts.items())},
        "pilot_overlap_sheets": 0,
        "pilot_overlap_signatures": 0,
        "panel_sha256": sha256_bytes(panel_bytes),
        "key_sha256": sha256_bytes(key_bytes),
        "pilot_panel_sha256": sha256_bytes(pilot_path.read_bytes()) if pilot_path.is_file() else None,
        "note": "Key file must never be included in model prompts. Families are strictly disjoint across train/dev/test.",
    }
    return panel_bytes, key_bytes, manifest


def main():
    panel_bytes, key_bytes, manifest = build_panel_v2()
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "panel_v2.jsonl").write_bytes(panel_bytes)
    (data_dir / "key_v2.jsonl").write_bytes(key_bytes)
    (data_dir / "panel_v2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
