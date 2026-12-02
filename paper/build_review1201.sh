#!/bin/sh
# Camera-ready build after the review of 2026-12-01: no macro regeneration (results_macros.tex unchanged;
# results_macros_review1201.tex comes from experiments/src/review1201/make_review_macros.py).
# Run from paper/:  sh ../../_ops/with_build_lock.sh sh build_review1201.sh
cd "$(dirname "$0")" || exit 1
rm -f main.aux main.bbl main.blg main.out
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build_rv_1.log 2>&1 || { grep -A5 "^! " build_rv_1.log | head -20; exit 1; }
bibtex main > bib_rv.log 2>&1 || { cat bib_rv.log; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build_rv_2.log 2>&1 || { grep -A5 "^! " build_rv_2.log | head -20; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build_rv_3.log 2>&1 || { grep -A5 "^! " build_rv_3.log | head -20; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build_rv_4.log 2>&1 || { grep -A5 "^! " build_rv_4.log | head -20; exit 1; }
pdftotext -layout main.pdf main_text_rv.txt
echo "pages: $(pdfinfo main.pdf | grep Pages | awk '{print $2}')"
echo "undefined refs/citations: $(grep -c 'undefined' build_rv_4.log)"
echo "overfull boxes: $(grep -c 'Overfull' build_rv_4.log)"
echo "underfull boxes: $(grep -c 'Underfull' build_rv_4.log)"
echo "rerun warnings: $(grep -c 'Rerun' build_rv_4.log)"
echo "'??' in PDF text: $(grep -c '??' main_text_rv.txt)"
pdffonts main.pdf | awk 'NR>2 {print $(NF-4), $(NF-3)}' | sort | uniq -c
echo "Type 3 fonts: $(pdffonts main.pdf | grep -c 'Type 3')"
pdfinfo main.pdf | grep -E '^(Title|Author|Pages|Page size)'
