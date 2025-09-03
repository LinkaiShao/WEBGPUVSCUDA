# WebGPU vs CUDA Matrix Multiplication Benchmark

A comprehensive performance comparison between GPU compute technologies for matrix multiplication operations.

## 🎯 Benchmarks Included

### CUDA Benchmark (Jupyter Notebook)
- **File**: `cuda_matmul_benchmark.ipynb`
- **Technology**: PyTorch + CUDA
- **Environment**: Requires CUDA-enabled GPU and PyTorch
- **Activation**: `source ~/tf-gpu/bin/activate`

### WebGPU/TensorFlow.js Benchmark (Web Application)
- **Files**: `index.html` + JavaScript modules
- **Technologies**:
  - Pure WebGPU (direct compute shaders)
  - TensorFlow.js + WebGPU backend
  - TensorFlow.js + WebGL backend  
  - TensorFlow.js + CPU backend
- **Environment**: Modern web browser with WebGPU support

## 🚀 Quick Start

### CUDA Benchmark
```bash
source ~/tf-gpu/bin/activate
jupyter notebook cuda_matmul_benchmark.ipynb
```

### Web Benchmark
```bash
# Simply open in browser - no server needed
open index.html
```

## 📊 Test Configuration

All benchmarks perform identical operations for fair comparison:

- **Operation**: Standard matrix multiplication `C = A × B`
- **Matrix Sizes**: 128×128 to 4096×4096
- **Data Type**: 32-bit floating point
- **Iterations**: 10,000 per test (configurable)
- **Warmup**: 100 iterations (excludes shader/kernel compilation)
- **Synchronization**: Proper GPU sync to measure actual compute time

## 🔧 Key Features

### Proper GPU Synchronization
- **CUDA**: `torch.cuda.synchronize()` before/after timing
- **WebGPU**: `await device.queue.onSubmittedWorkDone()` 
- **TensorFlow.js**: `tf.time()` for accurate GPU kernel timing

### Optimized Timing
- Excludes data transfer overhead
- Excludes shader/kernel compilation time
- Measures pure compute performance

### Comprehensive Comparison
- Native CUDA performance
- Browser-based GPU compute (WebGPU)
- High-level framework overhead (TensorFlow.js)
- Backend comparison (WebGPU vs WebGL vs CPU)

## 🎨 Visualization

The web benchmark includes interactive charts showing:
- Execution time vs matrix size
- GFLOPS comparison across technologies
- Performance scaling analysis

## 🌐 Browser Requirements

For WebGPU support:
- Chrome 113+ or Edge 113+
- Enable WebGPU flags: `chrome://flags`
  - "Unsafe WebGPU" → Enabled
  - "WebGPU Developer Features" → Enabled
- Restart browser

Fallback: WebGL backend (still GPU-accelerated)

## 📈 Expected Performance Order

1. **CUDA** - Native, optimized CUBLAS kernels
2. **TensorFlow.js + WebGPU** - Optimized framework with WebGPU
3. **TensorFlow.js + WebGL** - Mature WebGL implementation
4. **Pure WebGPU** - Manual compute shaders
5. **TensorFlow.js + CPU** - CPU baseline

## 🛠️ Technical Details

### Matrix Multiplication Implementation
- **Algorithm**: Standard `O(N³)` nested loops
- **CUDA**: Uses optimized CUBLAS via PyTorch
- **WebGPU**: Custom compute shader with 16×16 workgroups
- **TensorFlow.js**: Framework's optimized kernels

### Performance Metrics
- **Timing**: High-precision `performance.now()`
- **GFLOPS**: `2 × N³ operations / time_seconds / 1e9`
- **Statistics**: Mean, std dev, min/max over all iterations

## 📁 Project Structure

```
webgpuVScuda/
├── index.html                 # Main web benchmark interface
├── app.js                     # Main application logic
├── webgpu-benchmark.js        # WebGPU implementation
├── tfjs-benchmark.js          # TensorFlow.js implementation
├── styles.css                 # UI styling
├── cuda_matmul_benchmark.ipynb # CUDA/PyTorch benchmark
└── README.md                  # This file
```

## 🎯 Use Cases

- **Performance Research**: Compare GPU compute technologies
- **Framework Evaluation**: Understand overhead of different approaches  
- **Hardware Analysis**: Benchmark specific GPU capabilities
- **Educational**: Learn GPU programming concepts

## 🚨 Notes

- Results will vary significantly based on hardware
- WebGPU is still experimental in some browsers
- CUDA requires NVIDIA GPU with proper drivers
- Large matrices may exceed GPU memory limits