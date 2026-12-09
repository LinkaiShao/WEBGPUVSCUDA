class TFJSBenchmark {
    constructor() {
        this.initialized = false;
        this.backend = null;
    }

    async initialize(preferredBackend = null) {
        // Special handling for WebGPU backend
        if (preferredBackend === 'webgpu') {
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
                
                // Check if WebGPU backend is registered
                const registeredBackends = tf.engine().registryFactory;
                console.log('Registered TensorFlow.js backends:', Object.keys(registeredBackends));
                
                if (!('webgpu' in registeredBackends)) {
                    throw new Error('WebGPU backend not registered in TensorFlow.js. Make sure @tensorflow/tfjs-backend-webgpu is loaded.');
                }
                
                // Set WebGPU backend
                const success = await tf.setBackend('webgpu');
                if (!success) {
                    throw new Error('Failed to set WebGPU backend - tf.setBackend returned false');
                }
                
                await tf.ready();
                
                // Double-check that we actually got webgpu
                const currentBackend = tf.getBackend();
                console.log('Current TensorFlow.js backend:', currentBackend);
                if (currentBackend !== 'webgpu') {
                    throw new Error(`Expected webgpu backend, but got ${currentBackend}`);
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
            } catch (e) {
                // Don't fall back automatically for WebGPU - throw the error
                console.error(`TensorFlow.js WebGPU backend failed: ${e.message}`);
                throw e;
            }
        }
        
        // For non-WebGPU backends, try the requested backend
        if (preferredBackend && preferredBackend !== 'webgpu') {
            const backends = [preferredBackend];
            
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
            
            if (!this.initialized) {
                throw new Error(`Failed to initialize ${preferredBackend} backend`);
            }
        } else {
            // No preferred backend - this shouldn't happen with our new structure
            throw new Error('Backend must be specified');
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

        // WebGPU backend may be slower, adjust iterations if needed
        if (this.backend === 'webgpu' && numIterations > 1000) {
            console.warn(`WebGPU backend detected. Reducing iterations from ${numIterations} to 1000 for better performance.`);
            numIterations = Math.min(numIterations, 1000);
            warmupIterations = Math.min(warmupIterations, 50);
        }

        console.log(`Starting ${this.backend} benchmark for ${matrixSize}x${matrixSize} matrices`);
        
        // Create random matrices ONCE - reuse them to avoid memory transfer overhead
        const matrixA = tf.randomNormal([matrixSize, matrixSize]);
        const matrixB = tf.randomNormal([matrixSize, matrixSize]);
        
        // Add a timeout wrapper for WebGPU operations
        const timeoutPromise = (promise, timeoutMs, operation) => {
            return Promise.race([
                promise,
                new Promise((_, reject) => 
                    setTimeout(() => reject(new Error(`${operation} timed out after ${timeoutMs}ms`)), timeoutMs)
                )
            ]);
        };

        // CRITICAL: Extended warmup for shader compilation and GPU warmup
        console.log(`TensorFlow.js warmup: ${warmupIterations} iterations (includes shader compilation)...`);
        
        // Special handling for WebGPU backend - it needs explicit synchronization
        if (this.backend === 'webgpu') {
            console.log('Using WebGPU-specific warmup with synchronization...');
            for (let i = 0; i < warmupIterations; i++) {
                if (i % 10 === 0) {
                    console.log(`Warmup progress: ${i}/${warmupIterations}`);
                }
                
                // For WebGPU, we need to ensure operations complete
                const result = tf.matMul(matrixA, matrixB);
                
                // Force synchronization every few iterations to prevent queue overflow
                if (i % 10 === 0) {
                    // Reading a single value forces GPU sync
                    await result.data();
                }
                
                result.dispose();
                
                // Allow browser to process events periodically
                if (i % 50 === 0) {
                    await tf.nextFrame();
                }
            }
        } else {
            // Standard warmup for other backends
            for (let i = 0; i < warmupIterations; i++) {
                const result = tf.matMul(matrixA, matrixB);
                result.dispose(); // Don't read data during warmup - avoid CPU/GPU sync
            }
        }
        
        // CRITICAL: Final sync after warmup to ensure GPU is ready
        await tf.nextFrame();
        
        // For WebGPU, do one more operation with full sync to ensure everything is ready
        if (this.backend === 'webgpu') {
            console.log('Finalizing WebGPU warmup...');
            const finalResult = tf.matMul(matrixA, matrixB);
            await finalResult.data();
            finalResult.dispose();
            await tf.nextFrame();
        }

        // Benchmark with COMPUTE-ONLY timing (no data transfers)
        console.log(`TensorFlow.js benchmark: ${numIterations} iterations (compute only)...`);
        const times = [];
        
        try {
            for (let i = 0; i < numIterations; i++) {
                if (i % 1000 === 0) {
                    console.log(`TFJS progress: ${i}/${numIterations}`);
                }

                // Special handling for WebGPU to prevent hanging
                if (this.backend === 'webgpu') {
                    // For WebGPU, add periodic synchronization to prevent queue overflow
                    if (i > 0 && i % 100 === 0) {
                        await tf.nextFrame();
                    }
                    
                    // Use a timeout to prevent infinite hanging
                    const timeInfo = await timeoutPromise(
                        tf.time(() => {
                            const result = tf.matMul(matrixA, matrixB);
                            result.dispose();
                            return null;
                        }),
                        5000,  // 5 second timeout per operation
                        `Benchmark iteration ${i}`
                    );
                    
                    times.push(timeInfo.kernelMs || timeInfo.wallMs);
                } else {
                    // Standard timing for other backends
                    const timeInfo = await tf.time(() => {
                        const result = tf.matMul(matrixA, matrixB);
                        result.dispose();
                        return null;
                    });
                    
                    times.push(timeInfo.kernelMs || timeInfo.wallMs);
                }
            }
        } catch (error) {
            console.error(`Benchmark failed: ${error.message}`);
            // Clean up on error
            matrixA.dispose();
            matrixB.dispose();
            throw error;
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