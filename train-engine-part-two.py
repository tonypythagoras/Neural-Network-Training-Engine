
"""Utilities for representing Tensors array and their computation dependencies."""

import math
import numpy as np
import torch
import torch.nn as nn

def unbroadcast(grad, shape):
    """Sum `grad` down to `shape` (undo NumPy broadcasting)."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """A tensor (any shape) plus the operation history needed for backprop."""

    def __init__(self, data, children=(), op='', label=''):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._prev = set(children)
        self._backward = lambda: None
        self.op = op
        self.label = label

    # ---------- basics ----------
    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, data={self.data})"

    @property
    def shape(self):
        return self.data.shape

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    # ---------- elementwise arithmetic (broadcasting-aware) ----------
    def __add__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += unbroadcast(other.data * out.grad, self.shape)
            other.grad += unbroadcast(self.data * out.grad, other.shape)
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __pow__(self, p):
        assert isinstance(p, (int, float)), "power must be int or float"
        out = Tensor(self.data ** p, (self,), f'**{p}')

        def _backward():
            self.grad += p * self.data ** (p - 1) * out.grad
        out._backward = _backward
        return out

    def __truediv__(self, other):
        return self * self._wrap(other) ** -1

    def __radd__(self, other):  return self + other
    def __rsub__(self, other):  return self._wrap(other) + (-self)
    def __rmul__(self, other):  return self * other
    def __rtruediv__(self, other): return self._wrap(other) * self ** -1

    # ---------- matrix multiplication ----------
    def __matmul__(self, other):
        other = self._wrap(other)
        out = Tensor(self.data @ other.data, (self, other), '@')

        def _backward():
            a, b, g = self.data, other.data, out.grad
            a2 = a[None, :] if a.ndim == 1 else a      # promote vectors to matrices
            b2 = b[:, None] if b.ndim == 1 else b
            if a.ndim == 1 and b.ndim == 1:
                g2 = g.reshape(1, 1)
            else:
                g2 = g
                if a.ndim == 1: g2 = np.expand_dims(g2, -2)
                if b.ndim == 1: g2 = np.expand_dims(g2, -1)
            ga = g2 @ np.swapaxes(b2, -1, -2)
            gb = np.swapaxes(a2, -1, -2) @ g2
            self.grad += unbroadcast(ga, a2.shape).reshape(a.shape)
            other.grad += unbroadcast(gb, b2.shape).reshape(b.shape)
        out._backward = _backward
        return out

    def __rmatmul__(self, other):
        return self._wrap(other) @ self

    # ---------- shape ops ----------
    @property
    def T(self):
        out = Tensor(self.data.T, (self,), 'T')

        def _backward():
            self.grad += out.grad.T
        out._backward = _backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), 'reshape')

        def _backward():
            self.grad += out.grad.reshape(self.shape)
        out._backward = _backward
        return out

    def __getitem__(self, idx):
        out = Tensor(self.data[idx], (self,), 'getitem')

        def _backward():
            np.add.at(self.grad, idx, out.grad)   # handles repeated indices
        out._backward = _backward
        return out

    # ---------- reductions ----------
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), 'sum')

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.shape)
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else np.prod(
            [self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis=axis, keepdims=keepdims) / float(n)

    # ---------- nonlinearities ----------
    def exp(self):
        out = Tensor(np.exp(self.data), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,), 'log')

        def _backward():
            self.grad += out.grad / self.data
        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), 'tanh')

        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0), (self,), 'relu')

        def _backward():
            self.grad += (self.data > 0) * out.grad
        out._backward = _backward
        return out

    # ---------- backprop driver ----------
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for p in v._prev:
                    build(p)
                topo.append(v)
        build(self)

        self.grad = np.ones_like(self.data)   # d(self)/d(self) = 1
        for v in reversed(topo):
            v._backward()
