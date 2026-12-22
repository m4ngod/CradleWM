# Beyond JEPA · CradleWM and a New Generation of World Models

Yuhang Yang · Independent Researcher · 22 December 2026

## Stage 30 · Learning a state equation from a test

[**Preprint · 43 pages**](stage30/CradleWM-Stage30.pdf) · [Browse LaTeX](stage30/source/article.tex) · [Download LaTeX](stage30/CradleWM-Stage30-LaTeX.zip) · [Supplementary Table S1](../research/stage30/Table-S1.pdf) · [Simulations and aggregate results](../research/stage30/README.md)

The first eight pages present CradleWM. Pages 3–4 show what a crossed experiment can diagnose. Pages 5–6 test how its outcome can teach the learner a new recurrence. Page 7 compares the graph-search implementation with vector JEPA, COMET and system identification on shared observations. Appendices C and D give the revision algorithm, worked cases, design-level results and paired sensitivity analyses.

| Review files | Contents |
| --- | --- |
| [Review PDF](stage30/review/CradleWM-Stage30-Anonymous.pdf) | Same scientific text in the anonymous review layout |
| [Review LaTeX](stage30/review/CradleWM-Stage30-Anonymous-Source.zip) | Editable manuscript, figures, style and bibliography |
| [Supplement](stage30/review/CradleWM-Stage30-Anonymous-Supplement.zip) | Table S1, all 18 conditions, code, protocols, earlier experiments and aggregate outputs |

The [root preprint](../CradleWM-1.0-Preprint.pdf) and the Stage 30 preprint are byte-identical. The review files omit the byline. The public repository identifies the author.

### Build the current paper

From [stage30/source](stage30/source/) or the source folder of the preprint ZIP, run the commands in the [build guide](stage30/source/README.md). The review ZIP opens directly in its source directory. Both builds use pdfLaTeX and BibTeX. Run `python -B research/verify_stage30.py` from the repository root to check that both editions use the same scientific sources and that the supplement matches the public experiments.

## Stage 25 editions · 21 December 2026

| Edition | PDF | Browse | LaTeX bundle |
| --- | --- | --- | --- |
| Short · 13 pages | [Read the short paper](short/CradleWM-Short.pdf) | [Source](short/source/article.tex) · [Replay](short/figures/REPLAY.md) | [Download ZIP](short/CradleWM-Short-LaTeX.zip) |
| Long · 71 pages | [Read the long paper](long/CradleWM-Long.pdf) | [Source](long/source/article.tex) · [Table checks](long/figures/) | [Download ZIP](long/CradleWM-Long-LaTeX.zip) |

The short edition retains eight pages of main text. Page 6 reports the six-family replication and page 7 compares rules at the same adoption quota. Page 8 reports the original matched comparison with vector JEPA, vector COMET and classical identification. In the long edition, the original unified experiment is on pages 64–68. Pages 69–71 give the expanded search, full transfer controls and the mixed-destination experiment. The two editions report the same Stage 25 results.

The [Stage 25 guide](../research/stage25/README.md) describes how to reproduce the aggregate tables. Run `python -B paper/short/figures/selection25.py` with ReportLab from the repository root to rebuild Figure 4 of the short edition from aggregate results.

## Build either Stage 25 edition

In a fresh checkout, open `short/source` or `long/source`. In a standalone bundle, open `source` after extraction. Both contain the figures, bibliography and local style files. Use a TeX Live installation with pdfLaTeX and BibTeX.

~~~sh
pdflatex -interaction=nonstopmode -halt-on-error article.tex
bibtex article
pdflatex -interaction=nonstopmode -halt-on-error article.tex
pdflatex -interaction=nonstopmode -halt-on-error article.tex
~~~

Each ZIP contains the named manuscript, bibliography, local style files and figures for typesetting. The [research directory](../research/studies.md) contains the algorithms and aggregate tables. For the earlier benchmark, [replay the experiment from the simulators](../research/stage24/README.md). Additional plotting and analysis scripts in the figures directories use locally generated study outputs. Both Stage 25 PDFs carry the author's name. Their hashes and the source bundle hashes are listed in the [release manifest](../research/studies.sha256).

## Historical manuscript and analyses

The [20 December Stage 13 edition](https://github.com/m4ngod/CradleWM/blob/4c18f31b5968c0f7f31e56a93c7a123e77e8c789/CradleWM-1.0-Preprint.pdf) extends the [19 December edition](https://github.com/m4ngod/CradleWM/blob/8d118d82093ce154ff64cdca604f5aa0f41926c7/CradleWM-1.0-Preprint.pdf). Its editable sources are in [source](source/). The historical program experiments and the equal-size comparison use the archived code and aggregate evidence in this directory. The [three subsequent studies](../research/README.md) have separate simulators, fitted programs, tests and instructions.
 
The equal-size comparison averages over uniform subsets of 63 out of 165 program-derived locations, with a single proposal per review. The expected recovery fraction differs from the observed fraction for the complete set. The motion study separates the matched JEPA comparison from the trajectory predictor. The new material follows changes of grammar, experiment design and memory capacity, including the outcomes that motivated each revision.

## Build the historical Stage 13 paper

From source/ in a fresh extraction, use pdfLaTeX (tested on TeX Live 2026) with the standard LaTeX packages. A prebuilt bibliography and vector figures are included.

```text
pdflatex -interaction=nonstopmode -halt-on-error article.tex
bibtex article
pdflatex -interaction=nonstopmode -halt-on-error article.tex
pdflatex -interaction=nonstopmode -halt-on-error article.tex
```

Existing ICML preprint formatting and bundled style dependencies are retained. The manuscript is a research preprint. To regenerate only the three Stage 10 vector figures, use Python with ReportLab and run python -B scripts/figures.py from the paper directory. This is optional.

## Audit the evidence

Use a fresh extraction. The data checks need only the standard library. The experiments use Python 3.13.7 and NumPy 2.4.6, with assertions enabled and BLAS limited to one thread per worker. A new rerun can replace aggregate files in ablate/ and replay/. Use a separate checkout to preserve the published reference results.

```powershell
$env:PYTHONUTF8 = '1'
python -B scripts/check.py
python -B stage10/reproduce.py check
```

The following are separate optional reruns. They generate detailed records on the local drive.

```powershell
python -B stage10/reproduce.py replication
python -B ablate/sites.py stage10
python -B replay/replay.py stage10
python -B matched/verify.py
python -B matched/counts.py
```

The simulator-based experiments run on CPU. Floating point differences across builds can change discrete choices. Source tables and figures have no dependency on these reruns. The earlier Stage 8 and 9 holdout generators are excluded. For those historical retests we provide the reported group comparisons and retention tables. Stage 10 starts from the archived templates. The public repository contains the earlier research modules, and evidence/historical/ contains selected previously published tables. The package does not regenerate historical neural training, individual robot episodes or the original stage-seven runs.

## Read the result files

| Question | Main files |
|---|---|
| What changed from the preceding article? | source/opening.tex, newstudies.tex, motionbrief.tex, closing.tex, equal.tex, part11.tex, part12.tex, part13.tex |
| Which predecessor was used? | source/methods.tex and evidence/stage7 through evidence/stage9 |
| Local functions and reuse | stage10/out/results.csv, pairs.csv, shapes.csv, portability.csv and allocation_pairs.csv |
| Projection and planning | stage10/out/frontier.csv, frontier_pairs.csv, control.csv and control_pairs.csv |
| Retrospective removal of program-derived locations | ablate/PLAN.md, site_means.csv and site_pairs.csv |
| Equal count of 63 locations | matched/PLAN.md, lock.json, means.csv and gains.csv |
| Historical JEPA denominators | evidence/historical/brakes.csv and scripts/check.py |
| Return to previously studied generators | retest/reference/contrasts.csv and retest/reference/retention.csv |
| Fixed action sequences after a function change | replay/PLAN.md, replay.csv and intervals.csv |

In the input and planning studies, v9 denotes Program, grow denotes Curve, gp denotes the reviewed kernel and full denotes Full. The location ablation restricts only Curve sites. In that directory full denotes the full list of sites, without input rewiring. In a few earlier studies the label full denotes their own most complete version. Consult each module's protocol. Recovery is an object-level threshold on predictions. Adoption counts a change of model. The two can differ.

Use a fresh copy for each optional rerun. The equal-count scripts require the unchanged ablate/ and stage10/ directories and NumPy. The verification script compares 96 direct subset fits with the shortcut. The full rerun uses eight processes, writes per-group results locally to matched/private/ and regenerates matched/means.csv and matched/gains.csv. Its lock is a local integrity record for this retrospective computation. The input and output files and the original aggregate tables are included. Earlier neural weights and original per-object logs are excluded.
