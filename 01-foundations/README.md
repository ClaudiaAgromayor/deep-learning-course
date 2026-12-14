# 1. Foundations

What deep learning is, when to use it, and the tools you need before building a network.

**Code:** [numpy_basics.py](numpy_basics.py) · [pandas_basics.py](pandas_basics.py) · [tensors.py](tensors.py) · [pytorch_workflow.py](pytorch_workflow.py)

## AI, machine learning and deep learning

Deep learning learns a function from examples, using neural networks with many layers. It is useful when you can't write the rule by hand, like "is there a scratch on this surface?" or "which word comes next?".

![Deep learning sits inside neural networks, inside machine learning, inside AI](images/ai-ml-dl.svg)

| Level | Can do | Status |
|---|---|---|
| ANI (narrow AI) | specific, limited tasks: assistants, search engines, computer vision, LLM assistants | exists today |
| AGI (general AI) | any intellectual task a human can do | hypothetical; no scientific consensus that we have it |
| ASI (superintelligence) | surpasses human intelligence | theoretical |

## Types of learning

The first thing to check is whether your data has labels.

![Supervised: all labelled. Semi-supervised: a few labels. Unsupervised: no labels](images/learning-types.svg)

| Type | Data | Tasks and classic algorithms |
|---|---|---|
| Supervised | every example has its answer `y` | classification (random forest, decision tree, KNN, Naive Bayes, HMM, logistic regression, SVM, gradient boosting) and regression |
| Semi-supervised | a few labelled, many unlabelled | |
| Unsupervised | no labels | clustering (K-Means, hierarchical, DBSCAN) and dimension reduction (LAD, PCA) |

Classification predicts a category and regression predicts a number. Reinforcement learning is a different setting, where an agent learns from rewards.

> **Common mistake.** Logistic regression is a classification algorithm, despite its name.

### The running example

This course reuses one problem: 600 points forming two interleaved spirals. Each point has two features `(x1, x2)` and a label saying which spiral it belongs to, so it is supervised binary classification.

![600 points forming two interleaved spirals](images/spirals.png)

## Machine learning vs deep learning

In classic ML a person designs the features, for example the radius and angle of each point. A deep network learns its own features from the raw data.

![Classic machine learning needs hand-made features; a deep network learns them](images/ml-vs-dl.svg)

> **Common mistake.** Deep learning doesn't always win. With little data a simple model can beat a deep one.

| Problem | Classic ML | Deep learning |
|---|---|---|
| Classification | trees, logistic regression, SVM | CNN, RNN |
| Regression | linear regression, XGBoost | dense networks, TCN |
| Clustering | K-Means, hierarchical, DBSCAN | autoencoders, GNN |
| Anomaly detection | Isolation Forest, GMM | VAE, sparse autoencoders |
| Recommendation | collaborative filtering, matrix factorisation | embeddings, DNN |
| Language | Naive Bayes, TF-IDF + logistic regression | Transformers (BERT, GPT), LSTM |
| Images | PCA, K-Means, random forest | CNN, GAN |
| Speech | HMM, GMM | RNN, LSTM, GRU |
| Time series | ARIMA, STL | RNN, TCN |
| Games and control | Q-learning, SARSA, Monte Carlo | DQN, actor-critic |

![Object detection on a photo of a desk](images/object-detection.jpg)

<sub>Object detection with YOLOv3: MTheiler, CC BY-SA 4.0, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Detected-with-YOLO--Schreibtisch-mit-Objekten.jpg).</sub>

## Types of neural networks

![Families of networks: spatial, sequential, generative and structural data](images/network-families.svg)

| Network | Idea | Typical use |
|---|---|---|
| DNN (MLP) | fully connected layers | tables: churn, house prices |
| CNN | filters that slide over the image | images, video |
| RNN | keeps a memory along a sequence | time series, text |
| LSTM / GRU | RNNs with gates for long-term dependencies | speech, language |
| Transformer | self-attention over all tokens at once | BERT, GPT, translation |
| ResNet | skip connections so very deep networks still train | image backbones |
| Capsule network | CNN that keeps spatial hierarchies | images |
| Autoencoder / SAE | encode then decode, with a sparse code | anomaly detection, features |
| VAE | learns a latent distribution to generate data | generation |
| GAN | generator and discriminator compete | realistic images |
| RBM / DBN | generative feature learning; a DBN stacks RBMs | dimension reduction |
| GNN | works on nodes and edges | social networks, molecules |
| Hybrid | combines several architectures | autonomous systems |

By function, CNN, DCN and DCIGN handle images, and RNN, LSTM, GRU, ESN and NTM handle sequences. GAN and VAE generate; AE, DAE and SAE learn representations without labels.

Transfer learning is not an architecture: it reuses a network someone else already trained.

### Which one do I use?

Look at what one sample of your data is.

![Choose the network from what one sample of the data looks like](images/which-network.svg)

| Case | Network |
|---|---|
| Predict customer churn from 19 columns | MLP |
| Classify 50,000 photos of 10 objects | CNN |
| Classify X-rays with 800 labelled images | pretrained CNN with a new head |
| Forecast ridership from the last 28 days | LSTM / GRU |
| Sentiment of long reviews | Transformer |
| Translate a sentence | encoder-decoder Transformer |

![Sample handwritten digits from the MNIST dataset](images/mnist-digits.png)

<sub>MNIST samples: Josef Steppan, CC BY-SA 4.0, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:MnistExamples.png).</sub>

## Tools

| Layer | Libraries |
|---|---|
| Data | NumPy, SciPy, pandas or Polars |
| Plots and classic ML | Matplotlib, Seaborn, Plotly, scikit-learn, boosting libraries |
| Deep learning | PyTorch, TensorFlow/Keras, torchvision, OpenCV, Hugging Face |

You can run code locally (Jupyter, VS Code, PyCharm, Spyder) or in the cloud (Colab, Kaggle, SageMaker, Deepnote). Colab gives a free GPU with most packages installed, but sessions time out, files are lost and resources aren't guaranteed. The free tier has no terminal, so run shell commands in a cell with `!pip install ...`.

All the networks here are built with PyTorch.

### Environments

A virtual environment isolates each project's package versions, so two projects can use different versions of `torch`. Conda also manages Python itself and non-Python libraries such as CUDA, which `pip` + `venv` can't.

Miniconda is conda plus a base Python on the command line. Anaconda adds a graphical interface and 150+ packages. A typical install order is Python → CUDA → Miniconda → IDE → PyTorch.

| To | Command |
|---|---|
| Create | `conda create --name env python=3.9` |
| Activate / leave | `conda activate env` / `conda deactivate` |
| List / delete | `conda env list` / `conda remove --name env --all` |
| Manage packages | `conda install pkg=version`, `conda list`, `search`, `update`, `remove` |
| Use a channel | `conda install -c channel pkg` |
| Export / recreate | `conda env export > environment.yml` / `conda env create -f environment.yml` |
| Clone / clean | `conda create --name new --clone old` / `conda clean --all` |

| Need | Tool |
|---|---|
| Data science with C/C++ dependencies | Conda |
| Reproducible apps with pinned versions | Poetry, Pipenv |
| Switch environment inside a notebook | Jupyter kernels |
| Full isolation and cloud deployment | Docker |
| Log experiments | MLflow |

### Python and git

You need functions (`def`, `return`, `lambda`), lists, tuples, dicts, sets, classes (`__init__`, `self`) and imports. In git: `clone`, `status`, `add`, `commit`, `push`, `pull`, `branch`, `checkout`, `merge`.

## NumPy

A Python list can mix types and uses more memory. A NumPy array holds a single type and is much more efficient.

A vector has shape `(5,)` and a matrix `(4, 5)`; `(5, 1)` and `(1, 5)` are different shapes. Axis 0 is rows, axis 1 columns, axis 2 depth.

```python
a = np.array([[1, 2, 4, 5, 7], [2, 6, 7, 1, 9]])   # shape (2, 5)
a[1]            # [2 6 7 1 9]
a[1, 1]         # 6, same as a[1][1]
a[0, 0:3]       # [1 2 4]  (the end of a slice is excluded)
a.reshape(5, 2) # keeps the reading order
a.reshape(-1)   # shape (10,), NumPy works out the -1
a.sum(axis=0)   # [ 3  8 11  6 16]  one value per column
a.sum(axis=1)   # [19 25]           one value per row
a[a > 5]        # boolean mask
```

| Call | What it does |
|---|---|
| `np.zeros((3, 3))`, `np.random.random((3, 3))`, `np.arange(-3, 4)` | create arrays |
| `m[3:6:2, 3:6:2]` | step of 2: rows 3 and 5, columns 3 and 5 |
| `np.where(cond)` | indices where `cond` is true |
| `np.where(a == 255, 50, a)` | replace values, keep the rest |
| `np.sort(a, axis=0)` / `axis=1` | sort each column / row (default: last axis) |
| `np.flip(img, axis=0)` | upside down |
| `np.transpose(img, (1, 0, 2))` | swap height and width |
| `a * b` vs `a @ b` | element-wise vs matrix product |

Types are promoted `bool → int → float`: adding an integer to booleans gives integers.

### Images are arrays

An RGB image is an `(H, W, 3)` array: `img[:, :, 0]` is red, `1` green, `2` blue. `np.split(img, 3, axis=2)` gives three `(H, W, 1)` arrays.

![A colour photo split into its red, green and blue channels](images/rgb-channels.png)

<sub>Original photo: Jimmy Baikovicius, CC BY-SA 2.0, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Scarlett_Macaw.jpg).</sub>

`np.stack([r, g, b], axis=2)` gives `(H, W, 3)`, the image-file order. `axis=0` gives `(3, H, W)`, the PyTorch order.

## pandas

A DataFrame has `df.index` (row labels), `df.columns` and `df.shape`. `df['col']` returns a Series and `df[['col']]` a DataFrame.

| Task | Call |
|---|---|
| Read | `pd.read_csv` (`usecols`, `nrows`, `skiprows`), `read_excel` (`sheet_name`), `read_sql`, `read_json` (`orient`) |
| Inspect | `head()`, `tail()`, `info()`, `describe()` |
| Filter | `df[(df.age > 18) & (df.country == 'Spain')]`, with `&`, <code>&#124;</code>, `~` |
| Filter by list or text | `df.country.isin([...])`, `df.query('age > 18')` |
| Duplicates | `df.duplicated()`, `df.drop_duplicates()` |
| Change structure | `df.drop(columns=[...])`, `df.drop(index=5)`, `df.rename(columns={...})` |
| Transform | `apply(lambda x: x + 1)`, `.str.upper()`, `.str.contains()`, `.dt.year`, `.dt.month` |
| Group | `df.groupby('country')['age'].mean()`, `.agg({'age': ['mean', 'max']})` |
| Count | `value_counts()`, `unique()`, `nunique()`, `pivot_table()` |
| Sort and compute | `sort_values()`, `mean()`, `sum()`, `std()`, `corr()` |
| Combine | `pd.concat` (rows, or columns with `axis=1`), `pd.merge(..., how=)` |

In `merge`, `inner` keeps only matches and `outer` keeps everything. `left` keeps all left rows and `right` all right rows.

`df.iloc[1:4]` takes 3 rows by position. `df.loc[1:4]` takes 4 rows by label, because the end is included.

| | Matplotlib | Seaborn (built on Matplotlib) |
|---|---|---|
| Best for | custom plots | distributions and regressions |
| Input | arrays and lists | DataFrames |
| Style | detailed, manual | short, polished themes |

```python
fig, ax = plt.subplots()
ax.plot(x, y, marker="v", linestyle="--", color="r")
ax.set_xlabel("x"); ax.set_ylabel("y")
plt.show()

df["alcohol"].plot.hist()   # or sns.histplot(df["alcohol"])
```

## The PyTorch workflow

Every PyTorch program has the same five blocks. [pytorch_workflow.py](pytorch_workflow.py) runs them on the spirals.

![A PyTorch program: imports, data, model, training loop, evaluation](images/pytorch-blocks.svg)

## Tensors

A `torch.Tensor` is like a NumPy array that can also run on a GPU and compute gradients (autograd). NumPy only runs on the CPU and has no autograd, so data is converted to tensors before training.

![A scalar, a vector and a batch of samples with their labels](images/tensors.svg)

The batch always comes first. Images add more axes: `(B, C, H, W)`.

```python
X_t = torch.tensor(X_train, dtype=torch.float32)   # (336, 2) features
y_t = torch.tensor(y_train, dtype=torch.long)      # (336,) class ids
```

NumPy creates `float64` arrays and `torch.tensor` keeps that type. Ask for `float32`, because the layer weights are `float32`; class labels are `long`.

| Call | Note |
|---|---|
| `x.view(2, 6)` vs `x.reshape(2, 6)` | same result; `view` needs contiguous memory (fails after `.transpose`), `reshape` copies if it must |
| `x.reshape(-1, 1)` | turns a vector into one column |
| `t.detach().cpu().numpy()` | tensor to NumPy: leave the graph, move to CPU, convert |
| `torch.tensor(a)` / `np.array(t)` | array to tensor / CPU tensor to array |
| `array == tensor` | element-wise `True` values, although the types differ |

### Letters used for shapes

| Letter | Meaning | Example |
|---|---|---|
| N | samples in the dataset | `X_train (N, 2)` |
| B | samples in a batch | `x (B, 2)` |
| in, out | features of a layer | `nn.Linear(in, out)`: weight `(out, in)`, bias `(out,)` |
| H | hidden neurons | `(B, H)` |
| C | classes | logits `(B, C)`, targets `(B,)` |
| L | labels in multi-label | targets `(B, L)` |

The first axis counts samples and the last counts features. `nn.Linear` only changes the last one.

---

Next: [2. Neural networks](../02-neural-networks/README.md)
