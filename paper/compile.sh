#!/usr/bin/env bash
# Compile the RV-ESC paper with pdfLaTeX (run twice for cross-references).
set -e
cd "$(dirname "$0")"

echo "=== pass 1 ==="
pdflatex -interaction=nonstopmode main.tex || true

echo "=== pass 2 (resolve refs) ==="
pdflatex -interaction=nonstopmode main.tex || true

if [ -f main.pdf ]; then
  echo "=== done: main.pdf ($(du -h main.pdf | cut -f1)) ==="
else
  echo "=== compilation failed; check main.log ==="
  exit 1
fi
