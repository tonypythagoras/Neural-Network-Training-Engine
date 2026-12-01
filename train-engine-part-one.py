
import math
import numpy as np
import torch
import torch.nn as nn


class Value:
    """Represent a value produced by an operation and its child values."""

    def __init__(self, data, children=(), op='',label=''):
        self.op = op
        self.prev = set(children)
        self.data = data
        self.grad = 0.0
        self.label=label
        self.backward=lambda:None

    def __repr__(self):
        return f"Value {self.data}"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out=Value(self.data + other.data, (self, other), '+')

        def backward():
            self.grad +=1.0*out.grad
            other.grad +=1.0*out.grad
        out.backward=backward
        return out

    def __sub__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out= Value(self.data - other.data, (self, other), '-')
        def backward():
                    self.grad +=1.0*out.grad
                    other.grad +=1.0*out.grad
        out.backward=backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out= Value(self.data * other.data, (self, other), '*')
        def backward():
                    self.grad +=other.data*out.grad
                    other.grad +=self.data*out.grad
        out.backward=backward
        return out

    def __neg__(self):
        return self * -1

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "use float or int for power"
        out=Value(self.data ** other, (self,), f'**{other}')
        def backward():
             self.grad +=other * self.data ** (other-1) * out.grad
        out.backward=backward
        return out     

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other ** -1

    def __rtruediv__(self, other):
        return other * self ** -1
    def tanh(self):
        n=self.data
        t=(math.exp(n*2)-1)/(math.exp(n*2)+1)
        o=Value(t,(self,),"tanh")
        def backward():
             self.grad=(1-t**2)*o.grad
        o.backward=backward     
        return o
    def exp(self):
         x=self.data
         ep=math.exp(x)
         out=Value(ep,(self,),"exp")
         def backward():
              self.grad +=out.data * out.grad
         out.backward=backward
         return out
    def _backward(self):
     topo_list=get_topo(self)
     self.grad=1.0
     for node in reversed(topo_list):
          node.backward()



def get_topo(root):
     visited=set()
     topo_list=[]
     def topo(root):
          if root not in visited:
               visited.add(root)
               for child in root.prev:
                    topo(child)
               topo_list.append(root)

     topo(root)
     return topo_list 




class Neuron:
    def __init__(self,nin):
        self.w=[Value(np.random.randn()) for _ in range(nin)]
        self.b=Value(np.random.uniform(-1,1))


    def  __call__(self, x):
        sum=0
        for w,x in zip(self.w,x):
            sum +=w * x
        sum +=self.b
        out=sum.tanh()
        return out
    def parameters(self):
        return self.w + [self.b]
class Layer:
     def __init__(self,features,nun):
          self.neurons=[Neuron(features) for _ in range(nun)]

     def __call__(self, x):
          y=[a(x) for a in self.neurons]
          return y[0] if len(y)==1  else y
     def parameters(self):
          params=[]
          for neuron in self.neurons:
               params.extend(neuron.parameters())
          return params     
     
class MLP:
     def __init__(self,feature,layers_ft):
          z=[feature]+layers_ft
          self.layers=[Layer(z[i],z[i+1]) for i in range(len(layers_ft))]
                                
     def __call__(self, x):
          for layer in self.layers:
               x=layer(x)
          return x
     def parameters(self):
          params=[]
          for layer in self.layers:
               params.extend(layer.parameters())
          return params     
