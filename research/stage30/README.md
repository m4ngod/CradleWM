# Supplementary material for anonymous review

Table-S1.pdf reports all 18 conditions and descriptive paired intervals. Table-S1.tex is its editable source. Run the commands below in this directory to reproduce all aggregate results.

# CradleWM / learning a rule from a challenge

Use a fresh directory, Python 3.13.7 and NumPy 2.4.6 (tested on Windows x64, CPU, no network). Keep bytes unchanged when extracting. Run

    python -B reproduce.py 6

The number is a worker count. Do not use optimized mode. This verifies the manifest, checks all interfaces, reconstructs the earlier development sample and then the six-design confirmation, seals the predictions of each sample before terminal scoring, runs both audits, computes the rule histories and compares all six aggregate files per sample. It creates runs/ and refuses to reuse it. A different numerical backend can alter ties or feature choices. Record the first mismatch and the environment. The default comparison tolerates 1e-9 in numeric cells. All commands below use the extraction root.

For separate confirmation-only stages in another clean directory run

    python -B contracts.py main
    python -B run30.py predict main 6
    python -B run30.py score main 6
    python -B run30.py audit main
    python -B trace30.py runs/main
    python -B functions30.py runs/main

PROTOCOL.md and the learner were fixed before the six simulators. See protocol.lock, worlds.lock and checks.lock for SHA-256 lists. functions30.py adds a post-scoring implementation check for pathwise effects and nested validation. It never changes a prediction. These are local commitments. The development grid is historical. It is kept separate from all main estimates.

## Tables
* expected/main/primary.csv provides all five prespecified contrasts on dynamic recipient error R. Effects are rival minus targeted. R_gain compares the two benefits of editing. Interval tails are .005. f0 to f5 give design-specific means. without_f0 to without_f5 omit one design each.
* summary.csv contains all 18 arms. S is source error, R is error after local veto, forced bypasses the veto, and suffix 0 denotes affine. Reuse, harm and loop are proportions. The local reconstruction has no source offer. Its S and loop are placeholders. Fixed offers have no diagnosis. secondary.csv gives descriptive unadjusted intervals.
* per_design.csv gives counts by design with -1 for pooled. Mode 1 is dynamic, 2 instantaneous and 0 affine. lineage.csv traces dynamic proposals. dynamic_joint counts learned input-dependent dynamic rules selected, used and helpful under both margins. Never infer creation from map hashes alone. analysis.json documents resampling. The three identical frozen risks make the interactions equal to two direct contrasts.
* runs/GROUP/stats/dynamic_trace.csv and examples.json are regenerated locally for inspection. No private observation, per-trial evaluation or prediction files are distributed.
* worlds/d0 through d5 describe the hydraulic accumulator, photochromic film, mechanical carriage, electrothermal bridge, pinned magnetic domains and porous sorbent. The new receiver keeps the process, rotates the readout and receives three fresh trajectories. There is no cross-physics sharing between rows.
* legacy_check.py is an optional historical cross-check against a separately regenerated earlier unknown.csv. The previous-study.zip archive has its own instructions for the earlier paper experiments. It is not needed for the command above.


## Additional retrospective table

After reproduction run python -B overlap30.py runs/main for intersections of the two-site margins. In the first row A is the targeted new-rule success set and B the twelve-feature immediate control. Strict A includes any correctly diagnosed and used dynamic candidate. Any A includes every two-site improvement by targeted editing. The last block fixes the offer at the revised history candidate, retaining local veto. No overlap enters policy design or primary testing.
