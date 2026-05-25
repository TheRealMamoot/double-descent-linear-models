# Double Descent in Linear Regression

This project investigates the **double descent phenomenon** in synthetic linear regression models.

The experiments are based on the paper:

- [Reconciling modern machine-learning practice and the classical bias-variance trade-off](https://arxiv.org/abs/1812.11118)

The project studies how training error, test error, and parameter norm evolve as the complexity ratio:

$$
\frac{d}{n}
$$

increases.

Implemented models:
- Least Squares Regression
- Ridge Regression
- Gradient Descent

Additional experiments analyze:
- the effect of regularization,
- optimization dynamics,
- and label noise on interpolation behavior and generalization.

---

## Technologies

- Python
- NumPy
- Pandas
- Plotly
- Jupyter Notebook

---

## Usage

Clone the repository:

```bash
git clone https://github.com/TheRealMamoot/double-descent-linear-models.git
cd double-descent-linear-models
```

Install the requirements:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the main notebook provided in the repository to reproduce the experiments and generate the plots.

---

## References

- [Belkin et al. (2019)](https://arxiv.org/abs/1812.11118)
- [Hastie et al. (2019)](https://arxiv.org/abs/1903.08560)
- [Bartlett et al. (2020)](https://arxiv.org/abs/1906.11300)