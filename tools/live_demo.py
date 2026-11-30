"""Ask the live checkpoint a fixed set of questions and print exactly what it says.

    python tools/live_demo.py --checkpoint checkpoints/live-sft/best

No filtering, no canned text: every character printed came out of the model.
"""
import argparse
import json
from pathlib import Path

from boxz.config import GenerationConfig
from boxz.training.checkpoint import load_checkpoint
from boxz.chat.engine import ChatEngine

PROMPTS = [
    "hi",
    "who are you?",
    "what can you do?",
    "write html for a red box centred on the page",
    "how do i centre text in css?",
    "write javascript to reverse a string",
    "show me a rotating cube with three.js",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/live-sft/best")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--out", default="reports/live_demo.json")
    ap.add_argument("--routed", action="store_true",
                    help="let the math engine / template router answer first "
                         "(default: every reply comes from the weights)")
    args = ap.parse_args()

    ckpt = load_checkpoint(args.checkpoint)
    gen = GenerationConfig(max_new_tokens=args.max_new_tokens,
                           temperature=args.temperature, top_k=args.top_k)
    rows = []
    for q in PROMPTS:
        engine = ChatEngine(ckpt.model, ckpt.tokenizer,          # fresh conversation
                            model_only=not args.routed)
        r = engine.reply(q, gen)
        rows.append({"q": q, "a": r.text, "tokens": r.tokens_generated,
                     "seconds": round(r.seconds, 2), "finish": r.finish_reason})
        print(f"\n=== USER: {q}\n--- BOXZ ({r.tokens_generated} tok, "
              f"{r.tokens_generated / max(r.seconds, 1e-9):.0f} tok/s):\n{r.text}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": args.checkpoint, "rows": rows}, indent=2),
                   encoding="utf-8")
    print(f"\n[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
