import random
from MicroGrad.Value import Value

class Module:
    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0
    
    def parameters(self):
        return []
        
    

class Neuron(Module):
    #Definition of a single neuron with some inputs
    def __init__(self,nin,nonLin=True):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))
        self.nonLin = nonLin

    def __call__(self, x):
        ''' sumi = 0
         for (wi,xi) in zip(self.w,x):
             sumi += wi * xi
         act = sumi + self.b
         
         same functionality as line below'''
        act = sum((wi * xi for wi,xi in zip(self.w,x)),self.b) 
        return act.tanh() if self.nonLin else act
    
    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    #definition of a layer of Neurons, number of neurons in layer is determined by its number of outputs,
    #number of inputs to the layer is the number of neurons in its previous layer

    def __init__(self,nin, nout, **kwargs):
        self.neurons = [Neuron(nin,**kwargs) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        #if condition to return one output only if the layer contains one neuron and not a list of 1 output
        return outs[0] if len(outs) < 2 else outs
    
    def parameters(self):
        params = []
        for neuron in self.neurons:
            ps = neuron.parameters()
            params.extend(ps)
        return params
    

class MLP(Module):
    def __init__(self,nin,nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i],sz[i+1],nonLin=i!=len(nouts)-1) for i in range(len(nouts))]


    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
    