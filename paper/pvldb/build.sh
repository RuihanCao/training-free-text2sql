#!/usr/bin/env bash
# local build only: this TeX install lacks scalable versions of some fonts -> disable microtype expansion
f=${1:-main}
pdflatex -interaction=nonstopmode "\PassOptionsToPackage{expansion=false}{microtype}\input{$f.tex}" > /dev/null 2>&1
bibtex $f > /dev/null 2>&1
for i in 1 2; do pdflatex -interaction=nonstopmode "\PassOptionsToPackage{expansion=false}{microtype}\input{$f.tex}" > /dev/null 2>&1; done
grep -E "^!|Output written|Citation .* undefined|Reference .* undefined" $f.log | sort | uniq -c
