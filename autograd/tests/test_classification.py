"""Classification test script - red/blue data like Karpathy's micrograd demo."""

import sys
import os
import random
import math

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from autograd.neural_net import MLP
from autograd.engine import Scalar

try:
    import matplotlib.pyplot as plt
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Generate synthetic 2D data - two spiral-like clusters
def generate_data(n_samples=100):
    """Generate red/blue data points for binary classification."""
    data = []
    
    # Red class (label 0) - centered around (-0.5, -0.5)
    for _ in range(n_samples):
        angle = random.uniform(0, 2 * math.pi)
        radius = random.gauss(0.5, 0.1)
        x = -0.5 + radius * math.cos(angle)
        y = -0.5 + radius * math.sin(angle)
        data.append(([x, y], 0))
    
    # Blue class (label 1) - centered around (0.5, 0.5)
    for _ in range(n_samples):
        angle = random.uniform(0, 2 * math.pi)
        radius = random.gauss(0.5, 0.1)
        x = 0.5 + radius * math.cos(angle)
        y = 0.5 + radius * math.sin(angle)
        data.append(([x, y], 1))
    
    # Shuffle the data
    random.shuffle(data)
    return data

def visualize_classification(model, data, title="Classification Results"):
    """Visualize the classification results with decision boundary."""
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib not available. Skipping visualization.")
        return
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot decision boundary
    x_min, x_max = -1.5, 1.5
    y_min, y_max = -1.5, 1.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    
    # Compute predictions for each point in the grid
    Z = []
    for i in range(xx.shape[0]):
        row = []
        for j in range(xx.shape[1]):
            output = model([xx[i, j], yy[i, j]])
            row.append(output[0].data)
        Z.append(row)
    
    Z = np.array(Z)
    
    # Plot decision boundary
    plt.contourf(xx, yy, Z, levels=50, alpha=0.3, cmap='RdBu')
    plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
    
    # Plot training data
    red_x = [x[0] for x, y in data if y == 0]
    red_y = [x[1] for x, y in data if y == 0]
    blue_x = [x[0] for x, y in data if y == 1]
    blue_y = [x[1] for x, y in data if y == 1]
    
    plt.scatter(red_x, red_y, c='red', label='Red Class', alpha=0.7, edgecolors='black')
    plt.scatter(blue_x, blue_y, c='blue', label='Blue Class', alpha=0.7, edgecolors='black')
    
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    
    plt.tight_layout()
    plt.savefig('classification_results.png', dpi=150)
    print(f"\nVisualization saved as 'classification_results.png'")
    plt.close()

# Create model: 2 inputs -> [16, 16, 1] neurons (deeper network for classification)
model = MLP(nin=2, layerConfig=[16, 16, 1])

learning_rate = 0.01
epochs = 2000

print("=" * 60)
print("Classification Test - Red/Blue Data")
print("=" * 60)
print(f"Architecture: 2 -> [16, 16, 1]")
print(f"Learning rate: {learning_rate}")
print(f"Epochs: {epochs}\n")

# Generate training data
data = generate_data(n_samples=50)
print(f"Generated {len(data)} training samples")
print(f"Class distribution: {sum(1 for _, y in data if y == 0)} red, {sum(1 for _, y in data if y == 1)} blue\n")

# Training loop
for epoch in range(epochs):
    total_loss = 0
    correct = 0
    
    for x, y in data:
        # 1. Reset gradients
        model.zero_grad()
        
        # 2. Forward pass
        output = model(x)
        
        # 3. Classification loss (binary cross-entropy like)
        # For simplicity, use MSE loss but with sigmoid-like behavior
        # We want output close to 0 for class 0, close to 1 for class 1
        loss = (output[0] - y) ** 2
        
        # 4. Backward pass
        loss.backward()
        
        # 5. Update weights
        for p in model.parameters():
            p.data -= learning_rate * p.grad
        
        total_loss += loss.data
        
        # Count correct predictions (threshold at 0.5)
        prediction = 1 if output[0].data > 0.5 else 0
        if prediction == y:
            correct += 1
    
    accuracy = correct / len(data) * 100
    
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {total_loss:.4f}, Accuracy = {accuracy:.2f}%")

print("\n" + "=" * 60)
print("Training completed!")
print("=" * 60)

# Test on training data
print("\nTesting trained model on training data:")
correct = 0
for x, y in data[:10]:  # Show first 10 samples
    output = model(x)
    prediction = 1 if output[0].data > 0.5 else 0
    confidence = output[0].data if prediction == 1 else 1 - output[0].data
    label = "BLUE" if y == 1 else "RED"
    pred_label = "BLUE" if prediction == 1 else "RED"
    status = "✓" if prediction == y else "✗"
    print(f"{status} Input: ({x[0]:.2f}, {x[1]:.2f}) -> {label}, Predicted: {pred_label} (confidence: {confidence:.4f})")
    if prediction == y:
        correct += 1

# Calculate final accuracy on all data
correct = 0
for x, y in data:
    output = model(x)
    prediction = 1 if output[0].data > 0.5 else 0
    if prediction == y:
        correct += 1

final_accuracy = correct / len(data) * 100
print(f"\nFinal accuracy: {final_accuracy:.2f}%")

# Visualize the classification results
visualize_classification(model, data, title=f"Classification Results (Accuracy: {final_accuracy:.1f}%)")

# Visualize decision boundary (text-based)
print("\n" + "=" * 60)
print("Decision Boundary Visualization")
print("=" * 60)
print("Grid of predictions in range [-1.5, 1.5] x [-1.5, 1.5]")
print("R = RED (class 0), B = BLUE (class 1), . = uncertain\n")

grid_size = 15
for i in range(grid_size):
    row = ""
    for j in range(grid_size):
        x = -1.5 + j * (3.0 / (grid_size - 1))
        y = 1.5 - i * (3.0 / (grid_size - 1))
        output = model([x, y])
        prob = output[0].data
        
        if prob < 0.3:
            row += "R"
        elif prob > 0.7:
            row += "B"
        else:
            row += "."
    print(row)

print("\nLegend: R = RED region, B = BLUE region, . = decision boundary")
