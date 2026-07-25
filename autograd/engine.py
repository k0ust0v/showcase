"""
A scalar value supporting automatic differentiation.

Each Scalar stores:
- its numerical value
- its accumulated gradient
- references to the parent nodes that produced it
- a backward function used during backpropagation

The Tensor engine will later extend the same ideas to multidimensional arrays.
"""

import math

class Scalar:
    def __init__(self, num=0.0, parents=()):
        self.data = num
        self.grad = 0.0
        self._prev = set(parents)
        self._backward = lambda : None

    #addition    
    def __add__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        res = Scalar(self.data + other.data, (self, other)) #we need to return Scalar object
        def _backward():
            self.grad += res.grad
            other.grad += res.grad
        res._backward = _backward
        return res 
    
    #negation
    def __neg__(self):
        res = Scalar(self.data * -1, (self,))
        def _backward():
            self.grad += -res.grad
        res._backward = _backward
        return res
    
    #subtraction
    def __sub__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        return self + (-other)
    
    #multiplication
    def __mul__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        res = Scalar(self.data * other.data, (self,other))
        def _backward():
            self.grad += other.data * res.grad
            other.grad += self.data * res.grad
        res._backward = _backward
        return res

    def __radd__(self, other): # other + self
        other = other if isinstance(other, Scalar) else Scalar(other)
        return self + other

    def __rsub__(self, other): # other - self
        other = other if isinstance(other, Scalar) else Scalar(other)
        return other + (-self)

    def __rmul__(self, other): # other * self
        other = other if isinstance(other, Scalar) else Scalar(other)
        return self * other

    def __pow__(self,power):
        res = Scalar(self.data ** power, (self,))
        def _backward():
            self.grad += power * (self.data ** (power - 1)) * res.grad
        res._backward = _backward
        return res
    
    def __truediv__(self, other): # self / other
        other = other if isinstance(other, Scalar) else Scalar(other)
        return self * (other ** -1)
    
    def __rtruediv__(self, other): # other / self
        other = other if isinstance(other, Scalar) else Scalar(other)
        return other * (self ** -1)

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        res = Scalar(t, (self,))
        def _backward():
            self.grad += (1 - t**2) * res.grad
        res._backward = _backward
        return res

    def __repr__(self):
        return f"Scalar(data={self.data:.4f}, grad={self.grad:.4f})"

    def backward(self):
    # The concept of backward is we are first getting the topological order of the computation graph
    # and then we are computing the gradients in reverse order
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for parent in v._prev:
                    build_topo(parent)
                topo.append(v)
        build_topo(self)

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1.0 
        for v in reversed(topo):
            v._backward()

