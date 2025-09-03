class WebGPUBenchmark {
    constructor() {
        this.device = null;
        this.adapter = null;
        this.initialized = false;
    }

    async initialize() {
        if (!navigator.gpu) {
            throw new Error('WebGPU is not supported in this browser');
        }

        this.adapter = await navigator.gpu.requestAdapter();
        if (!this.adapter) {
            throw new Error('Failed to get WebGPU adapter');
        }

        this.device = await this.adapter.requestDevice();
        this.initialized = true;

        const info = this.adapter.requestAdapterInfo ? await this.adapter.requestAdapterInfo() : {};
        return {
            vendor: info.vendor || 'Unknown',
            architecture: info.architecture || 'Unknown',
            device: info.device || 'Unknown',
            description: info.description || 'WebGPU Device'
        };
    }

    createMatrixMultiplicationShader(matrixSize) {
        const workgroupSize = 16;
        return `
            @group(0) @binding(0) var<storage, read> matrixA : array<f32>;
            @group(0) @binding(1) var<storage, read> matrixB : array<f32>;
            @group(0) @binding(2) var<storage, read_write> matrixC : array<f32>;

            @compute @workgroup_size(${workgroupSize}, ${workgroupSize})
            fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
                let row = global_id.y;
                let col = global_id.x;
                let n = ${matrixSize}u;

                if (row >= n || col >= n) {
                    return;
                }

                var sum = 0.0;
                for (var k = 0u; k < n; k = k + 1u) {
                    sum = sum + matrixA[row * n + k] * matrixB[k * n + col];
                }
                
                matrixC[row * n + col] = sum;
            }
        `;
    }

    async benchmark(matrixSize, numIterations = 10000, warmupIterations = 100) {
        if (!this.initialized) {
            await this.initialize();
        }

        const elementCount = matrixSize * matrixSize;
        const byteSize = elementCount * Float32Array.BYTES_PER_ELEMENT;

        // Create random matrices (uniform distribution is fine for performance comparison)
        const matrixA = new Float32Array(elementCount);
        const matrixB = new Float32Array(elementCount);
        for (let i = 0; i < elementCount; i++) {
            matrixA[i] = Math.random() * 2 - 1;  // Uniform [-1, 1]
            matrixB[i] = Math.random() * 2 - 1;  // Uniform [-1, 1]
        }

        // Create GPU buffers
        const bufferA = this.device.createBuffer({
            size: byteSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            mappedAtCreation: true
        });
        new Float32Array(bufferA.getMappedRange()).set(matrixA);
        bufferA.unmap();

        const bufferB = this.device.createBuffer({
            size: byteSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            mappedAtCreation: true
        });
        new Float32Array(bufferB.getMappedRange()).set(matrixB);
        bufferB.unmap();

        const bufferC = this.device.createBuffer({
            size: byteSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        });

        // Create compute pipeline
        const shaderModule = this.device.createShaderModule({
            code: this.createMatrixMultiplicationShader(matrixSize)
        });

        const computePipeline = this.device.createComputePipeline({
            layout: 'auto',
            compute: {
                module: shaderModule,
                entryPoint: 'main'
            }
        });

        const bindGroup = this.device.createBindGroup({
            layout: computePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: bufferA } },
                { binding: 1, resource: { buffer: bufferB } },
                { binding: 2, resource: { buffer: bufferC } }
            ]
        });

        const workgroupSize = 16;
        const workgroupsPerDimension = Math.ceil(matrixSize / workgroupSize);

        // CRITICAL: Extended warmup for shader compilation and pipeline optimization
        console.log(`WebGPU warmup: ${warmupIterations} iterations (includes shader compilation)...`);
        for (let i = 0; i < warmupIterations; i++) {
            const commandEncoder = this.device.createCommandEncoder();
            const computePass = commandEncoder.beginComputePass();
            computePass.setPipeline(computePipeline);
            computePass.setBindGroup(0, bindGroup);
            computePass.dispatchWorkgroups(workgroupsPerDimension, workgroupsPerDimension);
            computePass.end();
            this.device.queue.submit([commandEncoder.finish()]);
            await this.device.queue.onSubmittedWorkDone();
        }

        // CRITICAL: Compute-only benchmark (no CPU/GPU data transfers)
        console.log(`WebGPU benchmark: ${numIterations} iterations (compute only)...`);
        const times = [];
        for (let i = 0; i < numIterations; i++) {
            if (i % 1000 === 0) {
                console.log(`WebGPU progress: ${i}/${numIterations}`);
            }
            
            // CRITICAL: Synchronize before timing to ensure GPU is idle
            await this.device.queue.onSubmittedWorkDone();
            
            const startTime = performance.now();
            
            const commandEncoder = this.device.createCommandEncoder();
            const computePass = commandEncoder.beginComputePass();
            computePass.setPipeline(computePipeline);
            computePass.setBindGroup(0, bindGroup);
            computePass.dispatchWorkgroups(workgroupsPerDimension, workgroupsPerDimension);
            computePass.end();
            
            this.device.queue.submit([commandEncoder.finish()]);
            
            // CRITICAL: Wait for GPU completion before stopping timer
            await this.device.queue.onSubmittedWorkDone();
            
            const endTime = performance.now();
            times.push(endTime - startTime);
        }

        // Clean up
        bufferA.destroy();
        bufferB.destroy();
        bufferC.destroy();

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

        const elementCount = matrixSize * matrixSize;
        const bytesPerMatrix = elementCount * Float32Array.BYTES_PER_ELEMENT;
        const totalBytes = bytesPerMatrix * 3; // A, B, and C matrices
        const totalMB = totalBytes / (1024 * 1024);

        return {
            bytesPerMatrix,
            totalBytes,
            totalMB,
            theoretical: `${totalMB.toFixed(2)} MB for 3 matrices of size ${matrixSize}x${matrixSize}`
        };
    }
}