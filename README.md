# Deep Learning

Notes, diagrams and runnable PyTorch code, from tensors to Transformers.

| Topic | What is inside |
|---|---|
| [1. Foundations](01-foundations/README.md) | what deep learning is, NumPy, pandas, tensors, the PyTorch workflow |
| [2. Neural networks](02-neural-networks/README.md) | neurons, activations, losses, backpropagation |
| [3. Training](03-training/README.md) | optimizers, batches, the training loop, overfitting |
| [4. Convolutional networks](04-cnn/README.md) | convolution, pooling, image classification |
| [5. Transfer learning](05-transfer-learning/README.md) | reusing pretrained networks |
| [6. Optimization](06-optimization/README.md) | schedules, early stopping, regularisation, clipping |
| [7. Recurrent networks](07-rnn/README.md) | RNN, LSTM, GRU, time series, text |
| [8. Transformers](08-transformers/README.md) | attention, encoder, decoder, language models |

## Run the code

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd 01-foundations
python pytorch_workflow.py
```

Run each script from its own folder. Some download a dataset or pretrained weights the first time.

[Image credits](credits.md)

**Authors:** Claudia Agromayor and Daniel Aguilera
