# Shortcuts for the gates in scripts/ci (which stays the one CI entry point; see README, "Testing").
# Every target tests this checkout: scripts/ci and tests/conftest.py put its src/ first.
BASE ?= origin/staging

.PHONY: check lint fast full identity deep

check: lint fast          ## before each push: ruff, then the fast tier (unit tests + chaos fast tier)

lint:
	ruff check .

fast:
	scripts/ci fast --base $(BASE)

full:                     ## once, at a PR's final head: every test, for its test log
	scripts/ci full

identity:                 ## when src/ or configs/ changed: outputs byte-identical to BASE?
	scripts/ci identity --base $(BASE)

deep:                     ## before staging is merged to main, not per PR
	scripts/ci deep
