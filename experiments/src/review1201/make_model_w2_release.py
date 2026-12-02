"""A1: write experiments/src/model_w2_release.py = model_w2.py with the two fallback constants selected on the training
release (a1_alpha.json, a1_gate.json).  Text generation only; nothing is run.

    python -I make_model_w2_release.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
RES = HERE.parents[1] / "results" / "review1201"


def main():
    a = json.loads((RES / "a1_alpha.json").read_text(encoding="utf-8"))["selected"]
    m = json.loads((RES / "a1_gate.json").read_text(encoding="utf-8"))["selected"]
    src = (SRC / "model_w2.py").read_text(encoding="utf-8")
    src, n1 = re.subn(r"^ALPHA0 = [0-9.]+", f"ALPHA0 = {float(a)!r}", src, count=1, flags=re.M)
    src, n2 = re.subn(r"^LOO_SE_MULT = [0-9.]+", f"LOO_SE_MULT = {float(m)!r}", src, count=1, flags=re.M)
    assert n1 == 1 and n2 == 1
    head = (f"# model_w2_release.py: model_w2.py with the fallback constants selected on the training release\n"
            f"# (ALPHA0 = {a:g}, LOO_SE_MULT = {m:g}; experiments/results/review1201/a1_alpha.json, a1_gate.json).\n")
    (SRC / "model_w2_release.py").write_text(head + src, encoding="utf-8", newline="\n")
    print(f"wrote model_w2_release.py with ALPHA0 {a:g}, LOO_SE_MULT {m:g}")


if __name__ == "__main__":
    main()
