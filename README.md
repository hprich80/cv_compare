# cv_compare

![PyPI version](https://img.shields.io/pypi/v/cv_compare.svg)

Tool to quickly compare the performance of a set of baseline ML methodologies using cross-validation.

* [GitHub](https://github.com/hprich80/cv_compare/) | [PyPI](https://pypi.org/project/cv_compare/)
* Created by [Harry Hesketh-Prichard](https://github.com/hprich80) | GitHub [@hprich80](https://github.com/hprich80) | PyPI [@hprich80](https://pypi.org/user/hprich80/)
* MIT License

## Installation
```bash
pip install cv_compare
```

## Usage
```python
from cv_compare import cv_compare
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500, random_state=1)

results = cv_compare(X, y, task='classification')

results.summary_table   # ranked table of mean scores
results.plot()          # boxplot of CV score distributions
```

## Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| X | array-like | required | Feature matrix |
| y | array-like | required | Target vector |
| model_task | str | `'classification'` | `'classification'` or `'regression'` |
| models | list | `None` | Replace default models with a custom list |
| add_models | list | `None` | Append models to the default list |
| random_state | int | `1` | Random seed |
| scaler | bool | `True` | Apply StandardScaler to each pipeline |
| cv_scoring | str | `None` | Sklearn scoring metric. Defaults to `'accuracy'` for classification and `'neg_root_mean_squared_error'` for regression |

## Models included

**Classification:** KNN, Logistic Regression, Decision Tree, Random Forest, Bagging (DT), Bagging (RF), AdaBoost, Gradient Boosting, Voting Classifier

**Regression:** Linear Regression, Decision Tree, Random Forest, Bagging (DT), Bagging (RF), AdaBoost, Gradient Boosting, Voting Regressor

## Development
```bash
git clone git@github.com:hprich80/cv_compare.git
cd cv_compare
pip install -e .
```

Run tests:
```bash
pytest
```

## Author

cv_compare was created in 2026 by Harry Hesketh-Prichard.

Built with [Cookiecutter](https://github.com/cookiecutter/cookiecutter) and the [audreyfeldroy/cookiecutter-pypackage](https://github.com/audreyfeldroy/cookiecutter-pypackage) project template.

## TODO

### Bug fixes
- [ ] Deduplicate model names where class name collision occurs e.g. `BaggingClassifier`

### New features
- [ ] Add `n_splits` as a user argument (currently hardcoded to 6)
- [ ] Add `best()` method to `CVResults` returning the top performing model name and score
- [ ] Add `worst()` method to `CVResults`
- [ ] Add `to_csv(path)` method to `CVResults` for exporting results

### Testing
- [ ] Improve test coverage above 50% threshold
- [ ] Add tests for `CVResults` methods individually

### Documentation
- [ ] Set up mkdocs documentation site
- [ ] Add usage examples with real dataset to README

### Packaging
- [ ] Remove Python 3.14 from CI matrix until released