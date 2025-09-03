class TFJSBenchmark {
    constructor() {
        this.initialized = false;
        this.backend = null;
    }

    async initialize(preferredBackend = null) {
        // Special handling for WebGPU backend
        if (preferredBackend === 'webgpu' || (!preferredBackend)) {
            try {
                // First check if WebGPU is available in browser
                if (!navigator.gpu) {
                    throw new Error('WebGPU not supported in browser');
                }
                
                // Test WebGPU adapter availability
                const adapter = await navigator.gpu.requestAdapter();
                if (!adapter) {
                    throw new Error('No WebGPU adapter available');
                }
                
                console.log('WebGPU adapter found, attempting TensorFlow.js WebGPU backend...');
                
                // Set WebGPU backend
                const success = await tf.setBackend('webgpu');
                if (success) {
                    await tf.ready();
                    
                    // Double-check that we actually got webgpu
                    if (tf.getBackend() !== 'webgpu') {
                        throw new Error(`Expected webgpu backend, but got ${tf.getBackend()}`);
                    }
                    
                    // Test with a simple operation
                    const testTensor = tf.tensor2d([[1, 2], [3, 4]]);
                    const result = tf.matMul(testTensor, testTensor);
                    await result.data();
                    testTensor.dispose();
                    result.dispose();
                    
                    this.backend = 'webgpu';
                    this.initialized = true;
                    console.log('✓ TensorFlow.js WebGPU backend successfully initialized!');
                    
                    return {
                        backend: this.backend,
                        description: `TensorFlow.js with WebGPU backend`,
                        webgpuAvailable: true
                    };
                }
            } catch (e) {
                console.log(`TensorFlow.js WebGPU backend failed: ${e.message}`);
                console.log('Falling back to other backends...');
            }
        }
        
        // If WebGPU failed or specific backend requested, try others
        if (!this.initialized) {
            const backends = preferredBackend ? [preferredBackend] : ['webgl', 'wasm', 'cpu'];
            
            for (const backend of backends) {
                try {
                    console.log(`Trying ${backend} backend...`);
                    const success = await tf.setBackend(backend);
                    if (success) {
                        await tf.ready();
                        
                        // Test the backend
                        const testTensor = tf.tensor2d([[1, 2], [3, 4]]);
                        const result = tf.matMul(testTensor, testTensor);
                        await result.data();
                        testTensor.dispose();
                        result.dispose();
                        
                        this.backend = backend;
                        this.initialized = true;
                        console.log(`✓ Successfully initialized ${backend} backend`);
                        break;
                    }
                } catch (e) {
                    console.log(`Backend ${backend} failed: ${e.message}`);
                }
            }
        }

        if (!this.initialized) {
            throw new Error('No TensorFlow.js backend available');
        }

        // Get backend info
        const env = tf.env();
        const features = env.features;
        
        return {
            backend: this.backend,
            webgl: features.WEBGL_VERSION || 'N/A',
            webglMaxTextureSize: features.WEBGL_MAX_TEXTURE_SIZE || 'N/A',
            parallelCompilation: features.WEBGL_USE_SHAPES_UNIFORMS || false,
            description: `TensorFlow.js with ${this.backend} backend`,
            webgpuAvailable: this.backend === 'webgpu'
        };
    }
    
    async switchBackend(backend) {
        try {
            await tf.setBackend(backend);
            await tf.ready();
            this.backend = backend;
            console.log(`Switched to ${backend} backend`);
            return true;
        } catch (e) {
            console.error(`Failed to switch to ${backend}: ${e.message}`);
            return false;
        }
    }

    async benchmark(matrixSize, numIterations = 10000, warmupIterations = 100) {
        if (!this.initialized) {
            await this.initialize();
        }

        // Create random matrices ONCE - reuse them to avoid memory transfer overhead
        const matrixA = tf.randomNormal([matrixSize, matrixSize]);
        const matrixB = tf.randomNormal([matrixSize, matrixSize]);

        // CRITICAL: Extended warmup for shader compilation and GPU warmup
        console.log(`TensorFlow.js warmup: ${warmupIterations} iterations (includes shader compilation)...`);
        for (let i = 0; i < warmupIterations; i++) {
            const result = tf.matMul(matrixA, matrixB);
            result.dispose(); // Don't read data during warmup - avoid CPU/GPU sync
        }
        
        // CRITICAL: One final sync after warmup to ensure GPU is ready
        await tf.nextFrame();

        // Benchmark with COMPUTE-ONLY timing (no data transfers)
        console.log(`TensorFlow.js benchmark: ${numIterations} iterations (compute only)...`);
        const times = [];
        
        for (let i = 0; i < numIterations; i++) {
            if (i % 1000 === 0) {
                console.log(`TFJS progress: ${i}/${numIterations}`);
            }

            // CRITICAL: Use tf.time() for accurate GPU timing without data transfer
            const timeInfo = await tf.time(() => {
                const result = tf.matMul(matrixA, matrixB);
                result.dispose(); // Dispose immediately - don't read data
                return null;
            });
            
            // tf.time() returns GPU kernel time in milliseconds
            times.push(timeInfo.kernelMs || timeInfo.wallMs);
        }

        // Clean up
        matrixA.dispose();
        matrixB.dispose();

        // Calculate statistics
        const avgTime = times.reduce((a, b) => a + b, 0) / times.length;
        const stdDev = Math.sqrt(times.reduce((sq, n) => sq + Math.pow(n - avgTime, 2), 0) / times.length);
        const minTime = Math.min(...times);
        const maxTime = Math.max(...times);
        
        // Calculate GFLOPS
        const flops = 2 * Math.pow(matrixSize, 3);
        const gflops = (flops / (avgTime * 1e-3)) / 1e9;

        return {
            avgTime,
            stdDev,
            minTime,
            maxTime,
            gflops,
            times
        };
    }

    async checkMemoryUsage(matrixSize) {
        if (!this.initialized) {
            await this.initialize();
        }

        const initialMemory = tf.memory();
        
        // Create matrices to check memory usage
        const matrixA = tf.randomNormal([matrixSize, matrixSize]);
        const matrixB = tf.randomNormal([matrixSize, matrixSize]);
        const matrixC = tf.matMul(matrixA, matrixB);
        
        const afterMemory = tf.memory();
        
        // Clean up
        matrixA.dispose();
        matrixB.dispose();
        matrixC.dispose();
        
        const bytesPerMatrix = matrixSize * matrixSize * 4; // Float32
        const totalBytes = bytesPerMatrix * 3;
        const totalMB = totalBytes / (1024 * 1024);
        
        return {
            bytesPerMatrix,
            totalBytes,
            totalMB,
            theoretical: `${totalMB.toFixed(2)} MB for 3 matrices of size ${matrixSize}x${matrixSize}`,
            actualNumBytes: afterMemory.numBytes - initialMemory.numBytes,
            actualNumTensors: afterMemory.numTensors - initialMemory.numTensors,
            actualMB: ((afterMemory.numBytes - initialMemory.numBytes) / (1024 * 1024)).toFixed(2)
        };
    }

    getBackendInfo() {
        if (!this.initialized) {
            return null;
        }

        const env = tf.env();
        const memory = tf.memory();
        
        return {
            backend: this.backend,
            features: env.features,
            flags: env.flags,
            memory: {
                numTensors: memory.numTensors,
                numDataBuffers: memory.numDataBuffers,
                numBytes: memory.numBytes,
                numBytesInGPU: memory.numBytesInGPU || 'N/A',
                unreliable: memory.unreliable
            }
        };
    }
}