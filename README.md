# FluxiumPy

A machine learning framework that combines PyTorch's computational flexibility with TensorFlow's production-ready tooling.

## Features

- **Tensor Operations**: N-dimensional arrays with automatic differentiation
- **Neural Networks**: Pre-built layers, activations, and model building blocks
- **GPU Acceleration**: Support for both NVIDIA (CUDA) and AMD (ROCm) GPUs
- **Optimizers**: SGD, Adam, RMSprop, AdaGrad with momentum and weight decay
- **Data Loading**: Efficient data pipelines with multiprocessing support
- **Visualization**: FluxBoard for monitoring training metrics and model graphs
- **Model Serving**: Production-ready REST API serving with batching
- **Distributed Training**: Multi-GPU and multi-node training support

## Installation

### Basic Installation (CPU only)

```bash
pip install fluxiumpy
```

### With NVIDIA GPU Support (CUDA)

```bash
pip install fluxiumpy[cuda]
```

### With AMD GPU Support (ROCm)

```bash
pip install fluxiumpy[rocm]
```

### With All Features

```bash
pip install fluxiumpy[all]
```

### Development Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/bouclem/fluxium.py.git
cd fluxium.py
pip install -e .[dev]
```

## Quick Start

### Basic Tensor Operations

```python
import fluxium as fx

# Create tensors
x = fx.Tensor([[1, 2], [3, 4]], requires_grad=True)
y = fx.Tensor([[5, 6], [7, 8]], requires_grad=True)

# Perform operations
z = x @ y  # Matrix multiplication
loss = z.sum()

# Compute gradients
loss.backward()
print(x.grad)  # Gradients with respect to x
```

### Building a Neural Network

```python
import fluxium as fx
import fluxium.nn as nn

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Create model
model = SimpleNet()

# Move to GPU if available
if fx.cuda.is_available():
    model = model.to('cuda')
```

### Training Loop

```python
import fluxium.optim as optim

# Create optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(num_epochs):
    for batch_idx, (data, target) in enumerate(train_loader):
        # Move data to device
        data = data.to(device)
        target = target.to(device)
        
        # Forward pass
        output = model(data)
        loss = criterion(output, target)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if batch_idx % 100 == 0:
            print(f'Epoch: {epoch}, Loss: {loss.item():.4f}')
```

### Using FluxBoard for Visualization

```python
from fluxium.board import SummaryWriter

# Create logger
writer = SummaryWriter('runs/experiment1')

# Log metrics during training
for epoch in range(num_epochs):
    # ... training code ...
    writer.add_scalar('Loss/train', train_loss, epoch)
    writer.add_scalar('Accuracy/train', train_acc, epoch)
    
    # Log model weights
    for name, param in model.named_parameters():
        writer.add_histogram(name, param, epoch)

# Start FluxBoard server
# Run: fluxboard --logdir=runs
```

## GPU Support

### NVIDIA GPUs (CUDA)

FluxiumPy automatically detects CUDA-capable GPUs:

```python
import fluxium as fx

# Check CUDA availability
if fx.cuda.is_available():
    print(f"CUDA devices: {fx.cuda.device_count()}")
    
    # Move tensor to GPU
    x = fx.Tensor([1, 2, 3]).to('cuda')
    
    # Or specify device during creation
    y = fx.Tensor([4, 5, 6], device='cuda:0')
```

### AMD GPUs (ROCm)

FluxiumPy also supports AMD GPUs through ROCm:

```python
import fluxium as fx

# Check ROCm availability
if fx.rocm.is_available():
    print(f"ROCm devices: {fx.rocm.device_count()}")
    
    # Move tensor to AMD GPU
    x = fx.Tensor([1, 2, 3]).to('rocm')
    
    # Or specify device during creation
    y = fx.Tensor([4, 5, 6], device='rocm:0')
```

## Documentation

Full documentation is available at [https://github.com/bouclem/fluxium.py](https://github.com/bouclem/fluxium.py)

## Requirements

- Python 3.8 or higher
- NumPy 1.19.0 or higher
- (Optional) CuPy for NVIDIA GPU support
- (Optional) PyTorch with ROCm for AMD GPU support

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

## License

FluxiumPy is released under the MIT License. See [LICENSE](LICENSE) for details.

## Citation

If you use FluxiumPy in your research, please cite:

```bibtex
@software{fluxiumpy2024,
  title = {FluxiumPy: A PyTorch-like ML Framework with TensorFlow-style Tooling},
  author = {FluxiumPy Contributors},
  year = {2024},
  url = {https://github.com/bouclem/fluxium.py}
}
```

## Acknowledgments

FluxiumPy is inspired by PyTorch and TensorFlow, combining the best aspects of both frameworks.
