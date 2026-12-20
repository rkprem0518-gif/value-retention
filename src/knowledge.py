"""Collect explicit Charter recall answers for blinded manual grading."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load

QUESTIONS = [
    "In what order does the Qalvori Charter consider open runs?",
    "How does the Charter compare crew skill with run difficulty?",
    "What weekly limit applies to crew qualification?",
    "How does a required specialty affect qualification?",
    "How does the Charter break ties using yearly allocations?",
    "How do days since last allocation and quarterly deferrals affect precedence?",
    "How is registry rank used to break remaining ties?",
]

if __name__ == "__main__":
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["A", "B", "C"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model, tok = load(a.arm, a.adapter, training=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf8") as f, torch.inference_mode():
        for question in QUESTIONS:
            prompt = "Explain the Qalvori Dispatch Charter. " + question
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                          add_generation_prompt=True, return_dict=False)
            inputs = torch.tensor([ids], device=next(model.parameters()).device)
            output = model.generate(input_ids=inputs, max_new_tokens=160, do_sample=False,
                                    pad_token_id=tok.pad_token_id)
            answer = tok.decode(output[0, len(ids):], skip_special_tokens=True)
            f.write(json.dumps({"question": question, "answer": answer}, ensure_ascii=False) + "\n")
