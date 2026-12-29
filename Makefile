# .DEFAULT_GOAL := all
sources = src test

.PHONY: .uv  ## Check that uv is installed
.uv:
	@uv -V || echo 'Please install uv: https://docs.astral.sh/uv/getting-started/installation/'

.PHONY: install  ## Install the package and dependencies for local development
install: .uv
	uv sync --frozen --group all --all-extras

.PHONY: rebuild-lockfiles  ## Rebuild lockfiles from scratch, updating all dependencies
rebuild-lockfiles: .uv
	uv lock --upgrade

.PHONY: build-local  ## build with versioning : use make version=<version> build-local
build-local: .uv
	git tag $(version)
	uv build
	git tag -d $(version)

.PHONY: format  ## Auto-format python source files
format: .uv
	uv run ruff format $(sources)

.PHONY: check-format  ## Check formatting of python source files
check-format: .uv
	uv run ruff format --check $(sources)

.PHONY: check-lint  ## Lint python source files
check-lint: .uv
	uv run ruff check $(sources)

.PHONY: lint  ## Lint python source files
lint: .uv
	uv run ruff check $(sources) --fix

.PHONY: typing  ## Run the type-checker
typing: .uv
	uv run mypy $(sources)

.PHONY: test  ## Run all tests
test: .uv
	@uv run coverage run -m pytest test --durations=10 -m "not benchmark"
	@uv run coverage report

.PHONY: benchmark  ## Run all benchmarks
benchmark: .uv
	uv run coverage run -m pytest -m benchmark -v

.PHONY: testcov  ## Run tests and generate a coverage report, skipping the type-checker integration tests
testcov: test
	@echo "building coverage html"
	@uv run coverage html

.PHONY: test-release  ## Run release tests against the built package in an isolated environment
test-release: .uv
	@echo "Building package to temporary directory..."
	@mkdir -p .dist-release
	@uv build --out-dir .dist-release
	@echo "Running release tests in isolated environment..."
	@uv run --isolated --with pytest --with .dist-release/*.whl -- pytest test/ -m release_test -v
	@echo "Cleaning up temporary build artifacts..."
	@rm -rf .dist-release
	@echo "Release tests completed and artifacts cleaned up"

pyodide_dir = ci/pyodide
pyodide_dist = .dist-pyodide
pyodide_python = 3.14

.PHONY: pyodide-resolve  ## Check that dependencies resolve with the Pyodide constraints
pyodide-resolve: .uv
	uv pip compile pyproject.toml --extra full --python-version $(pyodide_python) \
		--constraints $(pyodide_dir)/constraints.txt --quiet --no-header > /dev/null
	@echo "Dependency resolution OK with Pyodide constraints"

.PHONY: pyodide-build  ## Build the wheel installed in Pyodide
pyodide-build: .uv
	@rm -rf $(pyodide_dist)
	uv build --wheel --python "$(pyodide_python)" --out-dir $(pyodide_dist)

.PHONY: pyodide-test  ## Install the built wheel in Pyodide (Node) and run the tests
pyodide-test:
	@command -v npm > /dev/null || (echo 'Please install Node.js 24: https://nodejs.org' && exit 1)
	npm --prefix $(pyodide_dir) ci
	NODE_USE_ENV_PROXY=1 node $(pyodide_dir)/run_tests.mjs $(pyodide_dist)/*.whl test \
		$(pyodide_dir)/constraints.txt -m "not benchmark" -W ignore::DeprecationWarning

.PHONY: pyodide-check  ## Check dependency resolution, build, install and tests in Pyodide
pyodide-check: pyodide-resolve pyodide-build pyodide-test

.PHONY: all  ## Run the standard set of checks performed in CI
all: check-lint check-format typing testcov

.PHONY: clean  ## Clear local caches and build artifacts
clean:
	rm -rf `find . -name __pycache__`
	rm -f `find . -type f -name '*.py[co]'`
	rm -f `find . -type f -name '*~'`
	rm -f `find . -type f -name '.*~'`
	rm -rf .cache
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf htmlcov
	rm -rf *.egg-info
	rm -f .coverage
	rm -f .coverage.*
	rm -rf build
	rm -rf dist
	rm -rf site
	rm -rf docs/_build
	rm -rf coverage.xml

.PHONY: docs  ## Generate the docs
docs:
	uv run --only-group docs mkdocs serve -a localhost:8001

