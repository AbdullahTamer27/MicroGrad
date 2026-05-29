# MicroGrad

A from-scratch implementation of a scalar-valued autograd engine and a small neural network library, based on Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).

## Overview

This project builds two things:

1. **`Value`** — a scalar value wrapper that records every arithmetic operation to build a dynamic computation graph, then runs backpropagation through it to compute gradients.
2. **`NeuralNet`** — a minimal neural network library (`Neuron`, `Layer`, `MLP`) built on top of `Value`.

## Files

| File | Description |
|------|-------------|
| [`Value.py`](Value.py) | Autograd engine — `Value` class with operator overloading and `backward()` |
| [`NeuralNet.py`](NeuralNet.py) | Neural net primitives — `Neuron`, `Layer`, `MLP` |
| [`SmallExample.ipynb`](SmallExample.ipynb) | Notebook walking through example usage |

## How It Works

### Autograd Engine (`Value.py`)

Each `Value` node stores:
- `data` — the scalar value
- `grad` — gradient accumulated during backprop (starts at 0)
- `_prev` — the set of input `Value` nodes that produced this node
- `_backward` — a closure that applies the chain rule for this operation

Supported operations:

| Operation | Notes |
|-----------|-------|
| `+`, `-`, `*`, `/` | Standard arithmetic with Python int/float support |
| `**` | Power with int/float exponents |
| `.exp()` | `e^x` |
| `.tanh()` | Hyperbolic tangent (used as activation) |
| `.backward()` | Topological sort then reverse-mode autodiff |

Calling `.backward()` on the output node sets its gradient to 1, performs a topological sort of the full computation graph, and propagates gradients backward through every node.

### Neural Network (`NeuralNet.py`)

Built on `Value` using three classes:

- **`Neuron(nin)`** — a single neuron with `nin` random weights and a bias; applies `tanh` by default (linear if `nonLin=False`).
- **`Layer(nin, nout)`** — a layer of `nout` neurons each with `nin` inputs.
- **`MLP(nin, nouts)`** — a multi-layer perceptron; `nouts` is a list of layer sizes. The last layer is linear (no activation); all others use `tanh`.

All classes inherit from `Module`, which provides `zero_grad()` and `parameters()`.

## Usage

```python
from Value import Value
from NeuralNet import MLP

# Autograd example
x = Value(2.0)
y = x ** 2 + x * 3 + Value(1.0)
y.backward()
print(x.grad)  # dy/dx = 2x + 3 = 7.0

# MLP example — 3 inputs, two hidden layers of 4, one output
model = MLP(3, [4, 4, 1])

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
]
ys = [1.0, -1.0, -1.0]  # targets

# Simple training loop
for step in range(20):
    # forward
    ypred = [model(x) for x in xs]
    loss = sum((yp - yt)**2 for yp, yt in zip(ypred, ys))

    # backward
    for p in model.parameters():
        p.grad = 0.0
    loss.backward()

    # update
    for p in model.parameters():
        p.data -= 0.05 * p.grad

    print(f"step {step} loss {loss.data:.4f}")
```

## Requirements

- Python 3.x
- No external dependencies (only the standard `math` and `random` modules)

## Credits

Inspired by / built while following Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) lecture series.
