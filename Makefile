IMAGE_NAME ?= yvap:challenge
CLI := uv run python -m src.adapters.inbound.cli

.PHONY: run test benchmark release-check

run:
	@echo "NOT_READY: $(CLI) run is not implemented in Commit 02 scaffold"
	@exit 1

test:
	uv run pytest -q

benchmark:
	@echo "NOT_READY: $(CLI) benchmark is not implemented in Commit 02 scaffold"
	@exit 1

release-check:
	@echo "NOT_READY: $(CLI) release-check is not implemented in Commit 02 scaffold"
	@exit 1
