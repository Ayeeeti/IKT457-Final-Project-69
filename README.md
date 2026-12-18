# Logical Learning of Languages with Tsetlin Machines

Final project for **IKT457 – Tsetlin Machines**, University of Agder.

This project investigates whether a logic-based machine learning model can determine whether two text documents belong to the **same newsgroup category** or to **different categories**. It compares a Vanilla Tsetlin Machine (VTM) with a Hierarchical Tsetlin Machine (HTM) using a shared relational representation of documents from the 20 Newsgroups dataset.

## Repository structure

| File or directory | Description |
| --- | --- |
| [data_load.py](data_load.py) | Loads and inspects the original dataset. |
| [pair_generation.py](pair_generation.py) | Shared preprocessing, document splitting, pair generation and relational feature construction. |
| [vanilla_TM.py](vanilla_TM.py) | VTM training, evaluation, parameter sweeps, checkpointing and clause visualization. |
| [hierarchical_tm.py](hierarchical_tm.py) | HTM training, evaluation, model selection, CSV logging and clause visualization. |
| [requirements.txt](requirements.txt), [requirements-cuda.txt](requirements-cuda.txt) | Dependency manifests (see installation note below). |
| [htm_parameter_search_results.csv](htm_parameter_search_results.csv) | Previously recorded HTM hyperparameter comparison. |
| [clause_visualizations/](clause_visualizations/) | Saved HTM feature usage charts, heatmaps and CSV summaries. |
| [clause_visualizations_VTM/](clause_visualizations_VTM/) | Saved VTM feature usage charts, heatmaps and CSV summaries. |

## Installation

### Prerequisites

- Python and pip in an environment compatible with the selected CUDA package.
- An NVIDIA CUDA-capable GPU, compatible NVIDIA driver, CUDA toolkit and working PyCUDA setup for training either model.
- On Windows, Visual Studio C++ Build Tools with the C++ workload, as needed for CUDA compilation. The supplied VTM launcher selects Python 3.14; use the same interpreter for dependencies if using that launcher.
- Internet access on the first run to download the dataset (unless already cached).

Clone the repository:

```bash
git clone https://github.com/Ayeeeti/IKT457-Final-Project-69.git
cd IKT457-Final-Project-69
```

Install the Python dependencies directly in your chosen environment:

```bash
python -m pip install numpy scipy scikit-learn matplotlib pycuda "PyHierarchicalTsetlinMachineCUDA>=0.3.3"
```

> **Installation note:** At the time of writing, `requirements.txt` contains a self-reference (`-r requirements.txt`) and does not explicitly list Matplotlib. The direct installation command above avoids that recursive manifest. See the [CAIR CUDA implementation](https://github.com/cair/PyHierarchicalTsetlinMachineCUDA) for additional backend setup guidance. For the Windows batch launcher, substitute `py -3.14 -m pip` for `python -m pip`.

Check the dataset or run preprocessing independently (no GPU required):

```bash
python data_load.py
python pair_generation.py
```

## Running the experiments

Run the following commands from the repository root unless otherwise indicated. The scripts load the shared data pipeline automatically. The model seed is configurable; the split and pair-generation seeds are fixed in the data pipeline.

### Vanilla Tsetlin Machine (VTM)

Run the reported baseline configuration:

```bash
python vanilla_TM.py --epochs 100 --clauses 256 --threshold 32 --s 1.0 --number-of-state-bits 8 --seed 42 --append-negated --boost-true-positive-feedback 0 --experiment baseline --output-root runs/vtm
```

On Windows, if CUDA compilation requires the Visual Studio development environment, use the supplied launcher:

```powershell
.\run_vanilla_TM_cuda.bat --epochs 100 --clauses 256 --threshold 32 --s 1.0 --seed 42 --append-negated --experiment baseline --output-root runs/vtm
```

Other available options include:

- `--diagnostics`: report additional training and validation metrics at each epoch.
- `--sweep`: evaluate the eleven predefined VTM configurations, selecting the best by validation macro F1.
- `--resume <sweep-directory>`: resume an existing sweep when used together with `--sweep` and the original epoch count and seed.
- `--help`: list all command-line options.

For example, to run a full parameter sweep in a separate output directory:

```bash
python vanilla_TM.py --sweep --epochs 100 --seed 42 --output-root runs/vtm-sweep
```

### Hierarchical Tsetlin Machine (HTM)

Run the reported HTM baseline with 64 OR alternatives and two intermediate concepts. Use a separate working directory to avoid overwriting the checked-in HTM visualizations:

```bash
mkdir runs
cd runs
python ../hierarchical_tm.py --epochs 100 --clauses 20 --threshold 128 --s 40 --alternatives 64 --seed 42 --append-negated --results-csv htm_baseline.csv
cd ..
```

If `runs` already exists, skip the `mkdir` command. On Windows, run this in a CUDA-ready developer shell if required.


## References and resources

- Granmo, O.-C. (2018). [The Tsetlin Machine – A Game Theoretic Bandit Driven Approach to Optimal Pattern Recognition with Propositional Logic](https://arxiv.org/abs/1804.01508).
- Centre for Artificial Intelligence Research (CAIR). [Hierarchical Tsetlin Machine](https://github.com/cair/HierarchicalTsetlinMachine).
- Centre for Artificial Intelligence Research (CAIR). [PyHierarchicalTsetlinMachineCUDA](https://github.com/cair/PyHierarchicalTsetlinMachineCUDA).
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/).
- Scikit-learn: [20 Newsgroups dataset](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset) and [CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html).
