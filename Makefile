.PHONY: figures paper arxiv zenodo clean

figures:
	python3 experiments/generate_figures.py

paper: figures
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

arxiv: paper
	rm -rf dist/arxiv_stage && mkdir -p dist/arxiv_stage/figures
	sed 's|\.\./figures/|figures/|g' paper/main.tex > dist/arxiv_stage/main.tex
	cp paper/references.bib paper/icml_arxiv.sty paper/main.bbl dist/arxiv_stage/
	cp figures/fig1_method_and_failure_modes.pdf \
	   figures/fig2_theory_and_horizon_scaling.pdf \
	   figures/fig3_pareto_official_2048t.pdf \
	   figures/fig4_loao_3assay_and_tta_negative.pdf \
	   figures/fig5_cross_arch_and_sensitivity.pdf \
	   dist/arxiv_stage/figures/
	tar -czf dist/arxiv_submission.tar.gz -C dist/arxiv_stage .
	rm -rf dist/arxiv_stage

zenodo: arxiv
	tar --exclude='.git' --exclude='dist' --exclude='__pycache__' \
	    --exclude='*.aux' --exclude='*.log' --exclude='*.out' --exclude='*.blg' \
	    -czf dist/zenodo_release.tar.gz .

clean:
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.bbl paper/*.blg paper/*.toc
	rm -rf dist/arxiv_stage
