#!/bin/bash
# make_pdfs.sh : compile the four tutorial documents and copy each PDF into its folder.
# Requires pdflatex with the packages tcolorbox, listings, enumitem, booktabs, fancyhdr, hyperref.
set -e
build () {   # folder, tex basename, output pdf name
    ( cd "$1/doc" && for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error "$2.tex" > /dev/null; done )
    cp "$1/doc/$2.pdf" "$1/$3"
    echo "$1/$3"
}
build MD          md_tutorial          MD_tutorial.pdf
build AEMD        aemd_tutorial        AEMD_tutorial.pdf
build BTE         bte_tutorial         BTE_kaldo_tutorial.pdf
build BTE_ALAMODE bte_alamode_tutorial BTE_ALAMODE_tutorial.pdf
