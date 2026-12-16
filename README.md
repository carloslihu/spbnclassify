# spbnclassify

[![License: MIT](https://img.shields.io/github/license/carloslihu/spbnclassify)](LICENSE.txt)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2026.114740-blue)](https://doi.org/10.1016/j.patcog.2026.114740)

Python library for learning and inference with **semiparametric Bayesian network classifiers** (SP-BNCs), built on [PyBNesian](https://github.com/carloslihu/PyBNesian).

Gaussian classifiers are fast but restrictive, and kernel density estimation (KDE) is flexible but slow to evaluate.
An SP-BNC learns from the data which of the two each variable needs, and remains an interpretable probabilistic model.

<p align="center">
  <img src="images/SP-BNC.png" alt="Diagram of a semiparametric Bayesian network classifier">
</p>

The method is described in [*Semiparametric Bayesian network classifiers*](https://doi.org/10.1016/j.patcog.2026.114740) (Pattern Recognition, 2027).

## Contents

- [Classifiers](#classifiers)
- [Installation](#installation)
- [Usage](#usage)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Classifiers

`src.bnc` provides each structure in three versions, selected by the prefix of the class name: `Gaussian`, `KDE`, or `SemiParametric`.

| Structure | Class name after the prefix |
| --- | --- |
| Naive Bayes | `NaiveBayes` |
| Selective naive Bayes | `SelectiveNaiveBayes` |
| Tree-augmented naive Bayes | `TreeAugmentedNaiveBayes` |
| Super-parent one-dependence estimator | `SuperParentOneDependenceEstimator` |
| Averaged one-dependence estimators | `AveragedOneDependenceEstimator` |
| *k*-dependence Bayesian classifier | `KDependenceBayesian` |
| Max-*k* augmented naive Bayes | `MaxKAugmentedNaiveBayes` |
| Bayesian network-augmented naive Bayes | `BayesianNetworkAugmentedNaiveBayes` |
| Bayesian multinet | `BayesianMultinet` |

For example, `SemiParametricNaiveBayes` is the semiparametric version of naive Bayes.

## Installation

The requirements install PyBNesian from a wheel included in this repository, built for **Linux x86_64 and Python 3.10**.
The KDE and semiparametric models also need a working OpenCL device.

```sh
git clone https://github.com/carloslihu/spbnclassify.git
cd spbnclassify
pip install -r requirements.txt
```

For Python 3.12, first change the wheel in the first line of `requirements.txt` to the `cp312` one in `wheels/`.

## Usage

The package cannot be installed with pip yet, so run your code from the root of the repository.
The features must be continuous, and the class must be a categorical column.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.bnc import SemiParametricNaiveBayes

# One Gaussian and one bimodal feature, whose distributions depend on the class.
rng = np.random.default_rng(0)
is_b = rng.integers(0, 2, size=1000)
X = pd.DataFrame(
    {
        "gaussian": rng.normal(loc=is_b, scale=1.0),
        "bimodal": rng.normal(loc=rng.choice([-3, 3], size=1000) * is_b, scale=0.7),
    }
)
y = pd.Series(np.where(is_b, "b", "a"), name="label", dtype="category")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

model = SemiParametricNaiveBayes(true_label="label", seed=0)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)  # Columns follow model.classes_.

print((predictions.to_numpy() == y_test.to_numpy()).mean())  # Accuracy.
print(model.node_types())  # Distribution type learned for each variable.
```

The model learns that only the bimodal feature needs a kernel density:

```text
{'bimodal': CKDEFactor, 'gaussian': LinearGaussianFactor, 'label': DiscreteFactor}
```

## Reproducing the experiments

Run these commands from the root of the repository.

```sh
# Grid search over all the classifiers and datasets.
bash scripts/full-grid-search.sh

# Aggregated results and comparisons of the classifiers.
python -m src.experiments.classification.compare_models

# Approximate inference experiments and their analyses (add --quick for a short test run).
bash scripts/run-inference-experiments.sh
```

The full runs are long and use many parallel workers, so adapt the settings of the scripts to your machine.

The results are included in the repository:

- [Classification](data/results/spbnc-article): average and standard deviation for each model and dataset in the article.
- [Inference](data/results/inference): results of the approximate inference experiments.

## Roadmap

- [x] Gaussian, KDE, and semiparametric Bayesian network classifiers
- [x] Discrete Bayesian networks
- [ ] Installation with pip
- [ ] API documentation

## Citation

If you use this code in your research, please cite:

```bibtex
@article{li-huSemiparametricBayesianNetwork2027,
  title   = {Semiparametric {{Bayesian}} Network Classifiers},
  author  = {{Li-Hu}, Carlos and Larra{\~n}aga, Pedro and Bielza, Concha},
  journal = {Pattern Recognition},
  volume  = {182},
  pages   = {114740},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.114740}
}
```

## Contributing

Bug reports, suggestions, and pull requests are welcome.
Please read the [contributing guide](CONTRIBUTING.md) first, and use the [issue tracker](https://github.com/carloslihu/spbnclassify/issues) to report problems.

## License

Distributed under the [MIT License](LICENSE.txt).

## Contact

Carlos Li Hu: [GitHub](https://github.com/carloslihu), [LinkedIn](https://www.linkedin.com/in/carlos-li-hu), carloslihu96@gmail.com
