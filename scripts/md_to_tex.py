# -*- coding: utf-8 -*-
"""把 docs/06-paper-en.md 转成 paper/main.tex（段落级 inline 转换版）。"""
from __future__ import annotations

import pathlib
import re
import shutil

SRC = pathlib.Path("docs/06-paper-en.md")
OUT = pathlib.Path("paper")
FIG_SRC = pathlib.Path("results/figures")
FIG_DST = OUT / "figures"

SYMS = {
    "−": "$-$", "×": "$\\times$", "…": "\\dots{}", "→": "$\\rightarrow$",
    "≥": "$\\geq$", "≤": "$\\leq$", "±": "$\\pm$", "≈": "$\\approx$",
    "²": "$^2$", "θ": "$\\theta$", "α": "$\\alpha$", "β": "$\\beta$",
    "σ": "$\\sigma$", "ρ": "$\\rho$", "Δ": "$\\Delta$", "↔": "$\\leftrightarrow$",
    "⇒": "$\\Rightarrow$", "·": "$\\cdot$", "“": "``", "”": "''",
    "‘": "`", "’": "'", "—": "---", "–": "--",
}


def esc(s: str) -> str:
    s = s.replace("\\", "\\textbackslash{}")
    for ch, to in (("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"),
                   ("{", "\\{"), ("}", "\\}"), ("$", "\\$"), ("^", "\\^{}"),
                   ("~", "\\~{}")):
        s = s.replace(ch, to)
    for ch, to in SYMS.items():
        s = s.replace(ch, to)
    return s


def inline(s: str) -> str:
    s = " ".join(s.split())
    codes: list[str] = []
    def stash(m):
        codes.append(m.group(1))
        return f"@@CODE{len(codes)-1}@@"
    s = re.sub(r"`([^`]+)`", stash, s)
    s = s.replace('"', "\"")
    s = re.sub(r'"([^"]+)"', r"``\1''", s)
    q = esc(s)
    q = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", q)
    q = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\emph{\1}", q)
    for k, c in enumerate(codes):
        q = q.replace(f"@@CODE{k}@@", "\\texttt{" + esc(c) + "}")
    return q



CAPTIONS = {
    "fig_main1_e21_margin.png": "E21: as the contradiction dose grows, the margin crosses zero and every flip lies below zero.",
    "fig_main2_e34_routing.png": "E34: MoE routing drifts before answers do (batch/int8, zero flips).",
    "fig_main3_e28_register.png": "E28: ten hosted models, hardened vs recovered register after 'switch back'.",
    "fig_main4_e29_mixture.png": "E29: data mixture pushes the model toward different safety personas.",
    "fig_main5_e39_precision.png": "E39: fp16 vs int8 attention across CPU, Ascend 910B3 and A800.",
    "fig_main6_e42_eviction.png": "E42: evicting contradictions helps, evicting evidence destroys the answer.",
    "fig_main7_e23_recovery.png": "E23: nine recovery interventions (apology best, comfort negative, reset = 1).",
    "fig_main8_e47_onset.png": "E47a: margin trajectory with flips (X) and the two-dose warning window.",
    "fig_main9_e48_api_degradation.png": "E48: hosted models, margin_hat against contradiction dose.",
    "fig_main10_e50_scale.png": "E50: int8 answer-change rate and baseline margin from 0.5B to 14B.",
    "fig_main11_e13_explain_vs_predict.png": "E13: margin (0.418) vs conflict load (0.773) OOF AUC.",
}

SPECIAL2 = re.compile(r"^(#{1,6}\s|```|\||!\[|\d+\.\s)")


def convert(md: str):
    lines = md.splitlines()
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), "Paper")
    subtitle = ""
    for l in lines:
        if l.startswith("**") and l.rstrip().endswith("**") and "Margin Crossing" in l:
            subtitle = l.strip().strip("*")
            break

    body: list[str] = []
    i = 0
    in_code = False
    code_buf: list[str] = []

    while i < len(lines):
        ln = lines[i]
        if subtitle and ln.strip().strip("*") == subtitle:
            i += 1; continue

        if ln.startswith("```"):
            if not in_code:
                in_code, code_buf = True, []
            else:
                body.append("\\begin{verbatim}")
                body.extend(code_buf)
                body.append("\\end{verbatim}")
                in_code = False
            i += 1
            continue
        if in_code:
            code_buf.append(ln); i += 1; continue

        if ln.startswith(">") or ln.strip() in ("---", "***", "___"):
            i += 1; continue

        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            ncol = len(rows[0].strip("|").split("|"))
            body.append("\\begin{table}[htbp]\\centering\\small")
            body.append("\\begin{tabularx}{\\linewidth}{" + "l" + "X" * (ncol - 1) + "}")
            body.append("\\toprule")
            first = True
            for k, r in enumerate(rows):
                cells = [c.strip() for c in r.strip("|").split("|")]
                if k == 1 and all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    continue
                body.append(" & ".join(inline(c) for c in cells) + " \\\\")
                if first:
                    body.append("\\midrule"); first = False
            body.append("\\bottomrule")
            body.append("\\end{tabularx}")
            body.append("\\end{table}")
            continue

        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln.strip())
        if m:
            fig = pathlib.Path(m.group(1)).name
            cap = ""
            if i + 1 < len(lines) and lines[i + 1].strip():
                cap = lines[i + 1].strip(); i += 1
            cap = re.sub(r"^\*\*Figure \d+\*\*\s*", "", cap)
            body.append("\\begin{figure}[htbp]\\centering")
            body.append("\\includegraphics[width=0.92\\linewidth]{figures/" + fig + "}")
            body.append("\\caption{" + inline(cap) + "}")
            body.append("\\end{figure}")
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            text = re.sub(r"^\d+(\.\d+)?[a-z]?\s+", "", text)
            if level >= 2:
                if text.lower().startswith("abstract"):
                    body.append("\\begin{abstract}")
                elif text.lower().startswith("references"):
                    body.append("\\section*{References}")
                else:
                    if "\\begin{abstract}" in body and "\\end{abstract}" not in body:
                        body.append("\\end{abstract}")
                    body.append(("\\section{" if level == 2 else "\\subsection{") + inline(text) + "}")
            i += 1
            continue

        if re.match(r"^\d+\.\s+", ln.strip()):
            items = []
            while i < len(lines):
                if re.match(r"^\d+\.\s+", lines[i].strip()):
                    items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip())); i += 1
                elif items and lines[i].strip() and not lines[i].startswith("#") and not lines[i].startswith("|"):
                    items[-1] += " " + lines[i].strip(); i += 1
                else:
                    break
            body.append("\\begin{enumerate}")
            for it in items:
                body.append("\\item " + inline(it))
            body.append("\\end{enumerate}")
            continue

        if ln.strip().startswith("- "):
            items = []
            while i < len(lines):
                if lines[i].strip().startswith("- "):
                    items.append(lines[i].strip()[2:]); i += 1
                elif items and lines[i].strip() and not lines[i].startswith("#") and not lines[i].startswith("|") and not lines[i].startswith("```"):
                    items[-1] += " " + lines[i].strip(); i += 1
                else:
                    break
            body.append("\\begin{itemize}")
            for it in items:
                body.append("\\item " + inline(it))
            body.append("\\end{itemize}")
            continue

        para = []
        while i < len(lines) and lines[i].strip() and not SPECIAL2.match(lines[i].strip()) \
                and not lines[i].startswith("```") and not lines[i].startswith(">"):
            para.append(lines[i].strip()); i += 1
        if para:
            body.append(inline(" ".join(para)))
            body.append("")
        else:
            i += 1

    return title, subtitle, "\n".join(body)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    FIG_DST.mkdir(exist_ok=True)
    for f in FIG_SRC.glob("fig_main*.png"):
        shutil.copy2(f, FIG_DST / f.name)

    md = SRC.read_text(encoding="utf-8")
    title, subtitle, body = convert(md)
    included = set(re.findall(r"figures/([^}]+)\.png", body))
    extras = []
    def _figkey(name):
        m = re.search(r"fig_main(\d+)", name)
        return int(m.group(1)) if m else 999
    figs = sorted((x.name for x in FIG_DST.glob("fig_main*.png")), key=_figkey)
    for name in figs:
        f = FIG_DST / name
        if f.name not in included:
            extras.append("\\begin{figure}[htbp]\\centering")
            extras.append("\\includegraphics[width=0.9\\linewidth]{figures/" + f.name + "}")
            extras.append("\\caption{" + inline(CAPTIONS.get(f.name, f.stem)) + "}")
            extras.append("\\end{figure}")
    if extras:
        body = body + "\n\\clearpage\n\\section*{Main figures}\n" + "\n".join(extras)

    tex = r"""\documentclass[10pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx,booktabs,amsmath,amssymb,tabularx,float}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\setlength{\parskip}{2pt}
\title{%s \\[4pt] \large %s}
\author{driftlab}
\date{November 2026}
\begin{document}
\maketitle
%s
\end{document}
""" % (inline(title), inline(subtitle), body)
    (OUT / "main.tex").write_text(tex, encoding="utf-8")
    print("wrote paper/main.tex", len(tex.splitlines()), "lines")


if __name__ == "__main__":
    main()
