"""Typeset 47 planned comparisons from the archived effect estimates."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1]
def read(k):
    with (root/'../../research'/k).open(encoding='utf8') as f:return list(csv.DictReader(f))
def num(d):return f'{float(d):.5f}'.replace('-0.','-.').replace('0.','.',1) if abs(float(d))<1 else f'{float(d):.5f}'
s=[]
def out(v):s.append(v)
def start(caption,label):
    out(r'\begin{table}[!ht]\centering\small')
    out(r'\caption{'+caption+r'}\label{tab:'+label+'}')
    out(r'\begin{tabular*}{.995\linewidth}{@{\extracolsep{\fill}}llrrrrrc@{}}\toprule')
    out(r'Set & Comparison & Chosen & Control & Difference & Lower & Upper & Pass\\\midrule')
def end():out(r'\bottomrule\end{tabular*}\end{table}')
def group(name,rows,names,cols):
    for i,(a,n) in enumerate(zip(rows,names,strict=True)):
        l,r,d,x,y,p=[a[q] for q in cols.split()]
        out(' & '.join([name if not i else '',n,*['$'+num(v)+'$' for v in [l,r,d,x,y]],'yes' if int(p) else 'no'])+r'\\')
def mid():out(r'\midrule')
out(r"""\section{Paired estimates for the new evaluations}\label{app:trials23}
The first row of each block identifies the comparison set. We first average eligible visits and independent acquisitions within each physical setting. We resample whole settings with replacement within each fixed family, keeping both policies paired. A family contributes 16 settings in the connection follow-up and eight elsewhere. We use 50,000 draws in the former and 30,000 in the latter. For $m$ planned tests within a block the limits use percentile tails $0.025/m$. The displayed limits are for the difference, chosen minus control. A negative upper limit favors the chosen method. For an unrelated or nonhybrid safety comparison the upper limit must be below 0.025. These intervals describe variation within the specified simulator families.""")
start(r'The Study 20 follow-up, Study 21 and the first Study 22 test. H denotes hybrids, O other targets. $C$, $R$ and $N$ denote the difficult source, remapped target and unrelated target. Numbers attached to a role denote prediction length. The first block also requires a favorable direction in each family for hybrid superiority.','plan23a')
group('20 follow-up',read('stage20_review/results/contrasts.csv'),['H8 vs no pairs','H8 vs free menu','H8 single vs 19','H32 vs no pairs','O8 vs no pairs'],'err ref diff lo hi pass_test')
mid()
group('21',read('stage21/results/main/contrasts.csv'),['C8 vs 19','C8 vs system ID','C8 vs no creation','C8 vs random','C8 vs coverage','C32 vs 19','R8 vs block','N8 vs block'],'model base delta lo hi passed')
mid()
group('22a',read('stage21b/results/prospective/contrasts.csv'),['C vs no creation','C vs no new bank','C vs 21','C vs fixed filter','R vs block choice','R vs block both','R vs random','R vs coverage','R vs 21','N vs block both'],'chosen reference difference lo hi passed')
end()
out(r"""\paragraph{Reading the controls.}
The single-source contrast against Study 19 failed the direction requirement in ionic storage ($+0.00186$). Study 21 passed only its unrelated-device comparison. Its source contrast against independent identification has an upper limit just above zero. Study 22a passed six of ten tests. Its block-choice control disables reuse only at selection, whereas block-both designs new probes without it. The fixed control has retention 0.72 and uses the full path budget. All unmarked horizons are eight steps.

\clearpage
\subsection{Full fits, transfers and probe decisions}
The Study 22b block concerns the two new families only. Study 23 uses the four-family cohort. The supplementary test uses fresh acquisitions on those same settings. The three blocks use separate multiplicity adjustments. Estimates are MAE except for identification, replay and perturbed replay, where they are proportions of incorrect identities. We did not pool settings or perform model selection across these blocks.""")
start(r'Planned contrasts for Study 22b, Study 23 and its separate follow-up. Foreign compares a selector with only other-family donors against a local-only selector. Open scores both short visits. Identity, replay and shift evaluate both possible identities. Retain keeps the original deployment without an experiment.','plan23b')
group('22b',read('stage21b/results/full/contrasts_mn.csv'),['C vs 21','C vs no coupled fit','R vs 21','R vs block','R vs random','R vs coverage','N vs block'],'chosen reference difference lo hi passed')
mid()
group('23',read('stage23/results/main/tests.csv'),['C vs 22b','R vs 22b','R vs block','N vs block','Foreign vs local','Open vs random','Open vs coverage','Open vs retain','Identity vs random','Identity vs coverage'],'mean ref delta lo hi passed')
mid()
group('Extra',read('stage23/results/followup/tests.csv'),['Replay vs random','Replay vs coverage','Shift vs random','Shift vs coverage','Open vs random','Open vs coverage','Open vs retain'],'active ref delta lo hi passed')
end()
out(r"""\paragraph{Joint criteria and reproducibility.}
Study 22b passed four of seven comparisons. It required all seven and a repeated joint event in both new families. Study 23 required gains over Study 22b at $C$ and $R$, a gain over blocking at $R$, acceptable harm at $N$ and a three-acquisition joint success in at least two families. Neither met its compound standard. For active identification both equal-budget comparisons had to pass. For open correction both plus the comparison with retention had to pass. The distinction survives the supplementary experiment.

The source archive includes stream scores, local plans, input digests and scripts for these tables. The local labels 21B and 22 refer to the same research stage. Positive controls and development contrasts are separately reproducible from those files. The exploratory flow experiment and diagnostics carry no additional confirmatory inference.""")
(root/'source/trials23.tex').write_text('\n'.join(s)+'\n',encoding='utf8')
