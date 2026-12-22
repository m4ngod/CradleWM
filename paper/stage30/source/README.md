# Beyond JEPA · CradleWM and a New Generation of World Models

Yuhang Yang · Independent Researcher · 22 December 2026

Run these commands in this directory with TeX Live and BibTeX.

~~~sh
pdflatex -interaction=nonstopmode -halt-on-error article.tex
bibtex article
pdflatex -interaction=nonstopmode -halt-on-error article.tex
pdflatex -interaction=nonstopmode -halt-on-error article.tex
pdflatex -interaction=nonstopmode -halt-on-error article.tex
~~~

The output is article.pdf. The public preprint and the review edition use the same scientific text, figures, citations and tables. The public wrapper adds the author and preprint notice. Supplementary Table S1 and replication files are included separately in the research directory.
