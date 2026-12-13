PYTHON ?= python3
WORKERS ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg
ENGINE := experiments/attention
.PHONY: smoke build full bayes minimax ridge wide transformer figures plots verify analyze

smoke: build
	$(PYTHON) -m experiments.bayes --smoke
	$(PYTHON) -m experiments.minimax --smoke
	$(PYTHON) -m experiments.train ridge --smoke
	$(PYTHON) -m experiments.train transformer --smoke

build: $(ENGINE)/adam.so

$(ENGINE)/adam.so: $(ENGINE)/kernel.cpp $(ENGINE)/adam.cpp
	$(CXX) -std=c++17 -O3 -ffast-math -march=native -fPIC -shared $^ -o $@

bayes:
	$(PYTHON) -m experiments.bayes --workers $(WORKERS)

minimax:
	$(PYTHON) -m experiments.minimax

ridge:
	$(PYTHON) -m experiments.train ridge --workers $(WORKERS)

wide:
	$(PYTHON) -m experiments.wide --workers $(WORKERS)

transformer: build
	$(PYTHON) -m experiments.train transformer --workers $(WORKERS)

full: bayes minimax ridge wide transformer
	$(MAKE) analyze

analyze:
	$(PYTHON) -m experiments.analyze --fresh
	$(MAKE) plots

figures:
	$(PYTHON) -m experiments.analyze
	$(MAKE) plots

plots:
	$(PYTHON) -m plots.gaussian
	$(PYTHON) -m plots.models

verify:
	$(PYTHON) -m experiments.verify
	$(PYTHON) -m experiments.minimax --analytic
