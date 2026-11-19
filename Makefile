# usctimit-articulatory-tools — test targets
#   make test       fast suite (no torch / no SPARC)
#   make test-slow  SPARC-dependent end-to-end tests (torch CPU ok)
#   make test-all   everything
#   make compile    byte-compile every kept script

.PHONY: test test-slow test-all compile

test:
	pytest -m "not slow" -q

test-slow:
	pytest -m "slow" -q

test-all:
	pytest -q

compile:
	python -m compileall -q common usc_tools demos tests
