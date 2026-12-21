"""Recreate the two appendix tables from the five primary result files."""
from csv import DictReader
from decimal import Decimal as D
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER / "../../research"
if not ROOT.is_dir():
    ROOT = PAPER.parent.parent
COUNTS = {16: 8, 17: 13, 18: 12, 19: 12, 20: 12}


def load(stage):
    base = ROOT / f"stage{stage}" / "results"
    source = base / {19: "new", 20: "main"}.get(stage, "") / "primary.csv"
    if not source.exists():
        source = base / "primary.csv"
    rows = {}
    with source.open(encoding="utf-8-sig", newline="") as fp:
        for r in DictReader(fp):
            if not r["lo"] and not r["hi"]:  # descriptive only
                continue
            if stage == 16:
                assert r["policy"] == "adaptive"
                key = ("all", "8", r["arm"])
            elif stage == 17:
                assert r["policy"] == "adaptive"
                key = (r["scope"], r["h"], r["arm"])
            elif stage == 18:
                key = (r["policy"], r["h"], r["reference"] if r["method"] in ("cwm", "cost") else r["method"])
            elif stage == 19:
                key = (r["policy"], r["h"], r["ref"])
            else:
                key = (r["method"] + "-" + r["what"], r["h"], r["ref"])
            assert key not in rows, (stage, key)
            a = D(r.get("cwm") or r["new"])
            b = D(r.get("other") or r["base"])
            delta = D(r.get("delta") or r["diff"])
            low, high = D(r["lo"]), D(r["hi"])
            wins = int(r.get("wins") or r["win"])
            ties = int(r.get("ties") or r["tie"])
            losses = int(r.get("losses") or r["loss"])
            assert min(wins, ties, losses) >= 0 and wins + ties + losses == 32
            assert abs(a - b - delta) < D("1e-12") and low <= high
            rows[key] = (a, b, delta, low, high, wins, ties, losses)
    assert len(rows) == COUNTS[stage], (source, len(rows))
    return rows


def main():
    data = {s: load(s) for s in COUNTS}
    lines = [r"% Generated from the five primary.csv files by figures/comparisons.py."]
    emit = lines.append

    def table(label, caption, stretch):
        emit(r"\begin{table}[!ht]")
        emit(r"\centering\small")
        emit(r"\caption{" + caption + r"}\label{tab:paired" + label + "}")
        emit(r"\setlength{\tabcolsep}{3pt}")
        emit(r"\renewcommand{\arraystretch}{" + stretch + "}")
        emit(r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcrrrcr@{}}")
        emit(r"\toprule")
        emit(r"Comparison method & Horizon & Model & Control & $\Delta$ & Adjusted interval & W/T/L \\")
        emit(r"\midrule")

    def group(stage, label):
        if lines[-1] != r"\midrule":
            emit(r"\addlinespace[3.5pt]")
        emit(r"\multicolumn{7}{@{}l}{\textbf{Stage " + str(stage) + r"}\quad\textit{" + label + r"}} \\")
        emit(r"\addlinespace[0.5pt]")

    def row(stage, block, h, ref, name, kind=""):
        a, b, delta, low, high, wins, ties, losses = data[stage].pop((block, str(h), ref))
        if kind:
            name += r"\textsuperscript{" + kind + "}"
        h = "Cost" if h in ("paid", "cost") else str(h)
        signed = f"{delta:+.4f}"
        emit(f"{name} & {h} & {a:.4f} & {b:.4f} & $" + signed +
             f"$ & $[{low:+.4f}, {high:+.4f}]$ & {wins}/{ties}/{losses}" + r" \\")

    def end(notes):
        emit(r"\bottomrule")
        emit(r"\end{tabular*}\par")
        emit(r"\vspace{4pt}")
        emit(r"\begin{minipage}{\textwidth}\footnotesize")
        emit(notes)
        emit(r"\end{minipage}")
        emit(r"\end{table}")

    emit(r"\clearpage")
    emit(r"\section{Paired estimates for the sequential experiments}\label{app:paired20}")
    emit(r"""Each group names the model under test and the visits included in its mean.
The prediction outcome is mean absolute error over five channels at the last step of an unseen action sequence.
For each method we first average visits within a stream, then give all 32 streams equal weight.
The difference $\Delta$ subtracts the control from the model before rounding.
A negative value favors the model. W/T/L counts streams with lower, tied or higher values.

We draw 20,000 paired bootstrap samples of whole streams, resampling eight streams with replacement
within each of the four fixed simulator families. For a stage with $m$ prespecified comparisons,
the percentile limits use tail probabilities $0.025/m$ and $1-0.025/m$.
The five stages contribute $8,13,12,12,12$ comparisons respectively.
Intervals describe variation within each set of simulator families.""")
    table("1617", "Prediction and retention on two successive sets of 32 streams. Each visit supplies twelve traces. "
          "Each horizon uses 128 unseen action sequences per visit.", "1.38")
    group(16, "CradleWM with multiple predictor families, all nine visits")
    for ref, name, kind in [
            ("vcd", "VCD vector adaptation", "R"),
            ("comet", "COMET vector adaptation", "R"),
            ("jepa", "JEPA vector adaptation", "R"),
            ("sysid", "System identification with archive", "R"),
            ("whole", "Retrieve an intact model", "C"),
            ("whole_or_cold", "Retrieve or refit", "C"),
            ("disabled", "Disable local edits and composition", "R"),
            ("cold", "Fit from scratch", "")]:
        row(16, "all", 8, ref, name, kind)
    group(17, "CradleWM with editable predictors and five memory slots, all nine visits")
    for h in (8, 32):
        if h == 32:
            emit(r"\addlinespace[3pt]")
        for ref, name, kind in [
                ("legacy", "Stage 16 on the same observations", "R"),
                ("sysid", "System identification with archive", "R"),
                ("sysid_cold", "System identification from scratch", ""),
                ("plain", "Disable expression synthesis", "R"),
                ("off", "Disable local edits and composition", "R")]:
            row(17, "all", h, ref, name, kind)
    group(17, "Value-based retention, final three visits")
    for ref, name in [("fifo", "First in, first out"), ("lru", "Least recently used"),
                      ("diverse", "Diversity alone")]:
        row(17, "late", 8, ref, name, "R")
    end(r"""\textsuperscript{R}The control maintains its own state on the same observations.
\textsuperscript{C}The control selects from the focal model's existing history.
An intact-model lookup falls back to a fresh fit when the archive is empty.
The neural controls learn from vectors within each stream.
The retention comparisons measure forecast error over visits 7--9. Exact recovery is a separate outcome.""")
    emit(r"\clearpage")
    table("1820", "Observation budgets, active sensing and composition. Stages 18 and 19 use 128 test paths "
          "per visit and horizon. Stage 20 uses 512. Cost is the fraction of a 100-vector budget spent per visit.", "1.07")
    group(18, "Three traces, nine visits after support")
    for ref, name, kind in [
            ("cold", "Fit from scratch", ""),
            ("either", "Retrieve or refit", "C"),
            ("sysid", "System identification with archive", "R"),
            ("sysid_cold", "System identification from scratch", ""),
            ("no_cross", "Exclude swaps and joint assembly", "C")]:
        row(18, "few", 8, ref, name, kind)
    group(18, "Adaptive stopping, nine visits after support")
    row(18, "auto", 8, "full", "Twelve traces", "P")
    row(18, "auto", 8, "six", "Six traces", "P")
    row(18, "auto", 8, "sysid", "System identification with archive", "R")
    row(18, "auto", 32, "full", "Twelve traces", "P")
    row(18, "auto", "paid", "full", "Twelve traces", "P")
    group(18, "Twelve traces, nine visits after support")
    row(18, "full", 8, "static", "Disable register induction", "R")
    row(18, "full", 8, "legacy", "Stage 17 on the same observations", "R")
    group(19, "Active sensing and stopping, all eleven visits")
    for ref, name, kind in [
            ("random", "Random actions with stopping", "P"),
            ("matched", "Equal-count random replay", "C"),
            ("coverage", "Equal-count coverage replay", "C"),
            ("static", "Disable the program language", "R"),
            ("prev", "Stage 18 on the same observations", "R"),
            ("either", "Retrieve or refit", "C"),
            ("sysid", "System identification with archive", "R"),
            ("fixed", "Active sensing, twelve traces", "P")]:
        row(19, "active", 8, ref, name, kind)
    row(19, "active", 32, "fixed", "Active sensing, twelve traces", "P")
    row(19, "active", "cost", "fixed", "Active sensing, twelve traces", "P")
    group(19, "Three traces, nine visits after support")
    row(19, "few", 8, "cold", "Fit from scratch")
    row(19, "few", 8, "either", "Retrieve or refit", "C")
    group(20, "Autonomous selection, three traces on each of two hybrids per stream")
    for ref, name, kind in [
            ("single", "Exclude new pairs", "C"),
            ("stage19", "Stage 19 on the same observations", "R"),
            ("cold", "Fit from scratch", ""),
            ("sysid", "Single-device ARX/FIR ensemble", ""),
            ("direct", "Allow direct transplants", "C"),
            ("rewire", "Allow transplants and free rewiring", "C")]:
        row(20, "cwm-mixed", 8, ref, name, kind)
    row(20, "cwm-mixed", 32, "single", "Exclude new pairs", "C")
    group(20, "Autonomous selection, three traces on each of three nonhybrids per stream")
    row(20, "cwm-nonmixed", 8, "single", "Exclude new pairs", "C")
    group(20, "Four-parameter alignment with oracle sources, two hybrids per stream")
    for ref, name in [("uncalibrated", "Direct transplant"),
                      ("receiver", "Response with nine generic features"),
                      ("reversed", "Alignment with sources reversed"),
                      ("linear", "Response with two linear inputs")]:
        row(20, "ideal-mixed", 8, ref, name)
    end(r"""\textsuperscript{P}The control follows its own observation policy from empty memory.
\textsuperscript{R}It learns its own history on matched observations.
\textsuperscript{C}It uses the focal model's history. Equal-count replays leave later memory unchanged.
The Stage 20 restricted menus retain all nonpair options.
The last four rows use original source identities supplied after selection.""")
    assert all(not block for block in data.values()), data
    out = PAPER / "source" / "comparisons.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {sum(COUNTS.values())} verified paired comparisons to {out}")


if __name__ == "__main__":
    main()
