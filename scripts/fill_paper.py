"""Copy numbers from a finished run into the paper.

    python scripts/fill_paper.py results/agent_full_band/run1/results.json template.docx filled.docx

Every placeholder in the template looks like {{agent_tools_verified.f1}}; the key is the
path into results.json.  Missing keys are left in place and listed, so nothing is silently skipped."""
import json
import re
import sys

from docx import Document


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            out[key] = f"[{fmt(v[0])}, {fmt(v[1])}]"
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = fmt(v)
        else:
            out[key] = str(v)
    return out


def fmt(x):
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4f}" if abs(x) < 100 else f"{x:,.1f}"


def paragraphs(doc):
    yield from doc.paragraphs
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                yield from cell.paragraphs


def main(results, src, dst):
    vals = flatten(json.load(open(results)))
    doc, missing = Document(src), set()
    for p in paragraphs(doc):
        if "{{" not in p.text:
            continue
        for r in p.runs:
            def sub(m):
                k = m.group(1).strip()
                if k in vals:
                    return vals[k]
                missing.add(k); return m.group(0)
            new = re.sub(r"\{\{([^}]+)\}\}", sub, r.text)
            if new != r.text and "{{" not in new:
                r.text = new
                r.font.highlight_color = None          # no longer a placeholder
            else:
                r.text = new
    doc.save(dst)
    print("saved", dst)
    if missing:
        print("keys not found in results.json:", sorted(missing))


if __name__ == "__main__":
    main(*sys.argv[1:4])
