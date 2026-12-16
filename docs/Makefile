# Build the HTML documentation: make html  (output in _build/html)
SPHINXBUILD ?= sphinx-build
html:
	$(SPHINXBUILD) -W --keep-going -b html . _build/html
clean:
	rm -rf _build
.PHONY: html clean
