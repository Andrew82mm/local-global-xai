#!/usr/bin/env bash
# Fedora. Первый запуск с --install, автоматическая пересборка с --watch.
set -euo pipefail
cd -- "$(dirname -- "$0")"
options=()
case "${1:-}" in
  --install)
    options=(-g)
    sudo dnf install latexmk texlive-collection-latex texlive-pdftex \
      texlive-babel-russian texlive-hyphen-russian texlive-t2 texlive-lh texlive-cyrillic \
      texlive-cm-super texlive-amsmath texlive-geometry texlive-iftex \
      texlive-graphics texlive-float texlive-tools texlive-booktabs \
      texlive-xcolor texlive-caption texlive-hyperref
    ;;
  --watch) options=(-pvc -view=none) ;;
  '') ;;
  *) echo "Использование: ./latex.sh [--install|--watch]" >&2; exit 2 ;;
esac
if ! command -v latexmk >/dev/null || ! command -v pdflatex >/dev/null; then
  echo "Для установки в Fedora запусти в терминале: $PWD/latex.sh --install" >&2
  exit 1
fi
mkdir -p build
echo "PDF: $PWD/build/coursework.pdf"
engine=-pdf
if ! kpsewhich t2aenc.def >/dev/null; then
  engine=-xelatex
  echo "Для pdfLaTeX не хватает texlive-cyrillic. Использую XeLaTeX."
fi
exec latexmk "$engine" -interaction=nonstopmode -halt-on-error -file-line-error \
  -outdir=build "${options[@]}" coursework.tex
