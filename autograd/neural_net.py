#This class contains the definition of Neurons, Layer and MLP
import random
from .engine import Scalar

class Module():
    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

class Neuron(Module):
    def __init__(self, nin: int):
        # Randomly init weights in [-1, 1], one per input (nin of them).
        # Wrapped in Value so they're graph nodes, not plain floats — needed for backprop.
        self.w = [Scalar(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Scalar(0)
    
    def __call__(self,x):
        # Linear combination: sum(w * x) + b
        # Using zip to pair each weight with its corresponding input
        act = sum((wi*xi for wi,xi in zip(self.w, x)), self.b)
        # Apply activation function (tanh from scalar class)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]

class Layer(Neuron):
    def __init__(self, nin: int, nneuron: int):
        self.neuron = [Neuron(nin) for _ in range(nneuron)]

    def __call__(self, x):
        # All neurons in a layer receive the same input vector x
        # Each neuron has different weights, so they compute different
        # feature representations from the same input data        
        res = [n(x) for n in self.neuron]
        return res

    def parameters(self):
        params = []
        for n in self.neuron:
            params.extend(n.parameters()) # extend adds all elements from another iterable to a list
        
        return params

class MLP(Layer):
    def __init__(self, nin: int, layerConfig: list[int]):  # nLayer is a list of neurons per layer
        self.layer = []
        for l in layerConfig:
            self.layer.append(Layer(nin, l)) #l is nneuron
            nin = l # output of this layer becomes input to next layer
    
    def __call__(self, x):
        for layer in self.layer:
            xout = layer(x)
            #The variable xout gets transformed at each step—starting as raw input, 
            # becoming increasingly abstract feature representations 
            # through the network layers. 
            # This is how deep neural networks learn hierarchical features
        return xout

    def parameters(self):
        params = []
        for layer in self.layer:
            params.extend(layer.parameters())
        return params