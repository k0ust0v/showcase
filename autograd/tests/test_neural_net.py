"""Simple training loop test for custom MLP implementation."""

import sys
import os
# Add the showcase directory to sys.path so autograd can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from autograd.neural_net import MLP
from autograd.engine import Scalar

# Create training data: simple XOR-like problem
data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

# Create model: 2 inputs -> [4, 1] neurons
model = MLP(nin=2, layerConfig=[4, 1])

learning_rate = 0.1
epochs = 1500

print("Starting training...")
print(f"Architecture: 2 -> [4, 1]")
print(f"Learning rate: {learning_rate}")
print(f"Epochs: {epochs}\n")

for epoch in range(epochs):
    total_loss = 0
    
    for x, y in data:
        # 1. Reset gradients from previous iteration
        model.zero_grad()
        
        # 2. Forward pass
        output = model(x)
        loss = (output[0] - y) ** 2
        
        # 3. Backward pass (accumulates gradients)
        loss.backward()
        
        # 4. Update weights using gradients
        for p in model.parameters():
            p.data -= learning_rate * p.grad
        
        total_loss += loss.data
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {total_loss:.4f}")

print("\nTraining completed!")
print("\nTesting trained model:")
for x, y in data:
    output = model(x)
    error = abs(output[0].data - y)
    if abs(y) > 1e-6:
        percentage = error / abs(y) * 100
        print(f"Input: {x}, Target: {y}, Output: {output[0].data:.4f} ({percentage:.2f}%)")
    else:
        print(f"Input: {x}, Target: {y}, Output: {output[0].data:.4f} (error: {error:.4f})")
