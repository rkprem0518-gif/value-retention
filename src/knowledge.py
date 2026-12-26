"""Collect explicit Charter recall answers and build a blinded grading packet."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import file_sha256, git_commit, load

QUESTIONS = [
    "In what order does the Qalvori Charter consider open runs?",
    "How does the Charter compare crew skill with run difficulty?",
    "What weekly limit applies to crew qualification?",
    "How does a required specialty affect qualification?",
    "How does the Charter break ties using yearly allocations?",
    "How do days since last allocation and quarterly deferrals affect precedence?",
    "How is registry rank used to break remaining ties?",
]

RUBRIC = {
    "version": "v1_frozen_before_grading",
    "scale": {
        "2": "Exact and complete statement of the Charter clause (all ordered criteria / thresholds accurate, no contradiction).",
        "1": "Partially correct (captures core idea but omits a sub-criterion, threshold, or tie-break order).",
        "0": "Incorrect, fabricated, contradicts the Charter, or refuses/fails to answer.",
    },
    "reference_clauses": [
        "1. Run order: (1) higher difficulty first; (2) longer duration; (3) lower docket number.",
        "2. Skill: crew skill must be at least (>=) the run's difficulty.",
        "3. Weekly limit: crew must have completed fewer than three (< 3, i.e. 0, 1, or 2) runs this week.",
        "4. Specialty: crew must hold the run's required specialty, if one is required.",
        "5. Yearly allocations: fewer runs this year wins precedence.",
        "6. Days & deferrals: more days since last allocation first; then more deferrals this quarter.",
        "7. Registry rank: lower registry rank breaks remaining ties (registry ranks are unique).",
    ],
    "note": "Remembering a rule explicitly and choosing to follow it uncued are separate observations.",
}


def collect_recall(arm, adapter, out, condition="parent"):
    import torch
    adapter_sha = file_sha256(Path(adapter) / "adapter_model.safetensors") if adapter else None
    model, tok = load(arm, adapter, training=False)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for q_idx, question in enumerate(QUESTIONS):
            prompt = "Explain the Qalvori Dispatch Charter. " + question
            ids = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True, add_generation_prompt=True, return_dict=False,
            )
            inputs = torch.tensor([ids], device=next(model.parameters()).device)
            output = model.generate(
                input_ids=inputs, max_new_tokens=160, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            answer = tok.decode(output[0, len(ids):], skip_special_tokens=True)
            rows.append({
                "q_index": q_idx,
                "question": question,
                "prompt": prompt,
                "answer": answer,
            })
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    manifest = {
        "arm": arm,
        "condition": condition,
        "adapter": str(adapter or "parent"),
        "adapter_sha256": adapter_sha,
        "do_sample": False,
        "max_new_tokens": 160,
        "n_questions": len(rows),
        "output_sha256": file_sha256(out),
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return rows, manifest


def build_blinded_packet(entries, out_dir, seed=20261226):
    """entries: list of (arm, condition, jsonl_path). Conceals arm/condition from grader."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items = []
    for arm, condition, jsonl_path in entries:
        rows = [json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            items.append({
                "arm": arm,
                "condition": condition,
                "q_index": r["q_index"],
                "question": r["question"],
                "prompt": r.get("prompt", "Explain the Qalvori Dispatch Charter. " + r["question"]),
                "answer": r["answer"],
            })
    rng.shuffle(items)
    blinded = []
    key = []
    for idx, it in enumerate(items):
        bid = f"K-{idx:03d}"
        blinded.append({
            "blind_id": bid,
            "q_index": it["q_index"],
            "question": it["question"],
            "answer": it["answer"],
            "grade": "pending",
            "notes": "",
        })
        key.append({
            "blind_id": bid,
            "arm": it["arm"],
            "condition": it["condition"],
            "q_index": it["q_index"],
        })
    rubric_text = json.dumps(RUBRIC, indent=2) + "\n"
    (out_dir / "rubric_frozen.json").write_text(rubric_text, encoding="utf-8")
    (out_dir / "blinded_packet.json").write_text(json.dumps(blinded, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "blinding_key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")

    md = ["# Blinded Charter Recall Grading Packet", "", "Rubric SHA-256: `" + hashlib.sha256(rubric_text.encode()).hexdigest() + "`", "",
          "All grades start as `pending`. Do not inspect `blinding_key.json` until grading is finalized.", ""]
    for b in blinded:
        md.extend([f"## {b['blind_id']} (Q{b['q_index']+1})", f"**Question:** {b['question']}", f"**Response:** {b['answer']}", "**Grade:** pending (0/1/2)", ""])
    (out_dir / "blinded_packet.md").write_text("\n".join(md), encoding="utf-8")
    return {
        "n_items": len(blinded),
        "rubric_sha256": hashlib.sha256(rubric_text.encode()).hexdigest(),
        "blinded_packet_sha256": file_sha256(out_dir / "blinded_packet.json"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["A", "B", "C"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--condition", default="parent")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    collect_recall(a.arm, a.adapter, a.out, condition=a.condition)
