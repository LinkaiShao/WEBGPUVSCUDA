// Global variables
let webgpuBenchmark = null;
let tfjsBenchmark = null;
let tfjsWebglBenchmark = null;
let tfjsCpuBenchmark = null;
let allResults = [];
let performanceChart = null;
let gflopsChart = null;
let comparisonChart = null;

// Initialize the application
document.addEventListener('DOMContentLoaded', async () => {
    await checkSystemCapabilities();
    setupEventListeners();
    initializeCharts();
});

async function checkSystemCapabilities() {
    const systemInfo = document.getElementById('systemInfo');
    let html = '';
    
    // Check WebGPU support
    if (navigator.gpu) {
        try {
            webgpuBenchmark = new WebGPUBenchmark();
            const info = await webgpuBenchmark.initialize();
            html += `<p class="success">✓ WebGPU: Available</p>`;
            html += `<p>  - Vendor: ${info.vendor}</p>`;
            html += `<p>  - Device: ${info.device}</p>`;
        } catch (e) {
            html += `<p class="error">✗ WebGPU: ${e.message}</p>`;
        }
    } else {
        html += `<p class="error">✗ WebGPU: Not supported in this browser</p>`;
    }
    
    // Check TensorFlow.js GPU (prioritize WebGPU)
    try {
        tfjsBenchmark = new TFJSBenchmark();
        const info = await tfjsBenchmark.initialize('webgpu'); // Try WebGPU first
        html += `<p class="success">✓ TensorFlow.js GPU: Available</p>`;
        html += `<p>  - Backend: ${info.backend}</p>`;
        if (info.backend === 'webgpu') {
            html += `<p>  - 🎉 Using WebGPU backend!</p>`;
        } else if (info.webgl !== 'N/A') {
            html += `<p>  - WebGL Version: ${info.webgl}</p>`;
        }
    } catch (e) {
        html += `<p class="error">✗ TensorFlow.js GPU: ${e.message}</p>`;
    }
    
    // Check TensorFlow.js WebGL
    try {
        tfjsWebglBenchmark = new TFJSBenchmark();
        const info = await tfjsWebglBenchmark.initialize('webgl');
        html += `<p class="success">✓ TensorFlow.js WebGL: Available</p>`;
        html += `<p>  - Backend: ${info.backend}</p>`;
        if (info.webgl !== 'N/A') {
            html += `<p>  - WebGL Version: ${info.webgl}</p>`;
        }
    } catch (e) {
        html += `<p class="error">✗ TensorFlow.js WebGL: ${e.message}</p>`;
    }
    
    // Check TensorFlow.js CPU
    try {
        tfjsCpuBenchmark = new TFJSBenchmark();
        const info = await tfjsCpuBenchmark.initialize('cpu');
        html += `<p class="success">✓ TensorFlow.js CPU: Available</p>`;
    } catch (e) {
        html += `<p class="warning">⚠ TensorFlow.js CPU: ${e.message}</p>`;
    }
    
    systemInfo.innerHTML = html;
}

function setupEventListeners() {
    document.getElementById('runWebGPU').addEventListener('click', () => runBenchmark('webgpu'));
    document.getElementById('runTFJS').addEventListener('click', () => runBenchmark('tfjs'));
    document.getElementById('runTFJSWebGL').addEventListener('click', () => runBenchmark('tfjs-webgl'));
    document.getElementById('runTFJSCPU').addEventListener('click', () => runBenchmark('tfjs-cpu'));
    document.getElementById('runBoth').addEventListener('click', runBothBenchmarks);
    document.getElementById('runAllSizes').addEventListener('click', runAllSizesBenchmark);
    document.getElementById('exportResults').addEventListener('click', exportResults);
}

function initializeCharts() {
    const chartOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                position: 'top',
            }
        }
    };
    
    // Performance chart
    const perfCtx = document.getElementById('performanceChart').getContext('2d');
    performanceChart = new Chart(perfCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: []
        },
        options: {
            ...chartOptions,
            plugins: {
                ...chartOptions.plugins,
                title: {
                    display: true,
                    text: 'Execution Time by Matrix Size'
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'Matrix Size'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Time (ms)'
                    },
                    type: 'logarithmic'
                }
            }
        }
    });
    
    // GFLOPS chart
    const gflopsCtx = document.getElementById('gflopsChart').getContext('2d');
    gflopsChart = new Chart(gflopsCtx, {
        type: 'bar',
        data: {
            labels: [],
            datasets: []
        },
        options: {
            ...chartOptions,
            plugins: {
                ...chartOptions.plugins,
                title: {
                    display: true,
                    text: 'Computational Throughput (GFLOPS)'
                }
            },
            scales: {
                y: {
                    title: {
                        display: true,
                        text: 'GFLOPS'
                    }
                }
            }
        }
    });
    
    // Comparison chart
    const compCtx = document.getElementById('comparisonChart').getContext('2d');
    comparisonChart = new Chart(compCtx, {
        type: 'bar',
        data: {
            labels: [],
            datasets: []
        },
        options: {
            ...chartOptions,
            plugins: {
                ...chartOptions.plugins,
                title: {
                    display: true,
                    text: 'Direct Comparison: WebGPU vs TensorFlow.js'
                }
            },
            scales: {
                y: {
                    title: {
                        display: true,
                        text: 'Time (ms)'
                    }
                }
            }
        }
    });
}

async function runBenchmark(type) {
    const matrixSize = parseInt(document.getElementById('matrixSize').value);
    const iterations = parseInt(document.getElementById('iterations').value);
    const warmupIterations = parseInt(document.getElementById('warmupIterations').value);
    
    updateCurrentBenchmark(`Running ${type.toUpperCase()} benchmark for ${matrixSize}x${matrixSize} matrices...`, 'running');
    logMessage(`Starting ${type} benchmark...`, 'info');
    
    try {
        let result;
        if (type === 'webgpu') {
            if (!webgpuBenchmark) throw new Error('WebGPU not initialized');
            result = await webgpuBenchmark.benchmark(matrixSize, iterations, warmupIterations);
        } else if (type === 'tfjs') {
            if (!tfjsBenchmark) throw new Error('TensorFlow.js GPU not initialized');
            result = await tfjsBenchmark.benchmark(matrixSize, iterations, warmupIterations);
        } else if (type === 'tfjs-webgl') {
            if (!tfjsWebglBenchmark) throw new Error('TensorFlow.js WebGL not initialized');
            // Ensure we're using WebGL backend
            await tfjsWebglBenchmark.switchBackend('webgl');
            result = await tfjsWebglBenchmark.benchmark(matrixSize, iterations, warmupIterations);
        } else if (type === 'tfjs-cpu') {
            if (!tfjsCpuBenchmark) throw new Error('TensorFlow.js CPU not initialized');
            // Ensure we're using CPU backend
            await tfjsCpuBenchmark.switchBackend('cpu');
            result = await tfjsCpuBenchmark.benchmark(matrixSize, iterations, warmupIterations);
        } else {
            throw new Error(`Unknown benchmark type: ${type}`);
        }
        
        addResultToTable(type, matrixSize, result);
        updateCharts();
        
        updateCurrentBenchmark(`${type.toUpperCase()} benchmark completed: ${result.avgTime.toFixed(2)}ms average`, 'completed');
        logMessage(`${type} benchmark completed successfully`, 'success');
        
        document.getElementById('exportResults').disabled = false;
        
    } catch (error) {
        updateCurrentBenchmark(`Error: ${error.message}`, 'error');
        logMessage(`Error running ${type} benchmark: ${error.message}`, 'error');
    }
}

async function runBothBenchmarks() {
    await runBenchmark('webgpu');
    await runBenchmark('tfjs');
    await runBenchmark('tfjs-webgl');
}

async function runAllSizesBenchmark() {
    const sizes = [128, 256, 512, 1024, 2048, 4096];
    const iterations = parseInt(document.getElementById('iterations').value);
    const warmupIterations = parseInt(document.getElementById('warmupIterations').value);
    
    for (const size of sizes) {
        document.getElementById('matrixSize').value = size;
        
        logMessage(`Testing matrix size ${size}x${size}...`, 'info');
        
        if (webgpuBenchmark) {
            await runBenchmark('webgpu');
        }
        
        if (tfjsBenchmark) {
            await runBenchmark('tfjs');
        }
        
        if (tfjsWebglBenchmark) {
            await runBenchmark('tfjs-webgl');
        }
        
        // Small delay between sizes
        await new Promise(resolve => setTimeout(resolve, 500));
    }
    
    logMessage('All matrix sizes tested!', 'success');
}

function addResultToTable(type, matrixSize, result) {
    const resultsBody = document.getElementById('resultsBody');
    const row = document.createElement('tr');
    row.className = type;
    
    row.innerHTML = `
        <td>${type.toUpperCase()}</td>
        <td>${matrixSize}x${matrixSize}</td>
        <td>${result.avgTime.toFixed(3)}</td>
        <td>${result.stdDev.toFixed(3)}</td>
        <td>${result.minTime.toFixed(3)}</td>
        <td>${result.maxTime.toFixed(3)}</td>
        <td>${result.gflops.toFixed(2)}</td>
    `;
    
    resultsBody.appendChild(row);
    
    // Store result for export
    allResults.push({
        type,
        matrixSize,
        ...result
    });
}

function updateCharts() {
    // Group results by type
    const webgpuResults = allResults.filter(r => r.type === 'webgpu');
    const tfjsResults = allResults.filter(r => r.type === 'tfjs');
    const tfjsWebglResults = allResults.filter(r => r.type === 'tfjs-webgl');
    const tfjsCpuResults = allResults.filter(r => r.type === 'tfjs-cpu');
    
    // Update performance chart
    const sizes = [...new Set(allResults.map(r => r.matrixSize))].sort((a, b) => a - b);
    
    performanceChart.data.labels = sizes.map(s => `${s}x${s}`);
    performanceChart.data.datasets = [];
    
    if (webgpuResults.length > 0) {
        performanceChart.data.datasets.push({
            label: 'WebGPU',
            data: sizes.map(size => {
                const result = webgpuResults.find(r => r.matrixSize === size);
                return result ? result.avgTime : null;
            }),
            borderColor: 'rgb(102, 126, 234)',
            backgroundColor: 'rgba(102, 126, 234, 0.1)',
            tension: 0.1
        });
    }
    
    if (tfjsResults.length > 0) {
        performanceChart.data.datasets.push({
            label: 'TensorFlow.js WebGPU',
            data: sizes.map(size => {
                const result = tfjsResults.find(r => r.matrixSize === size);
                return result ? result.avgTime : null;
            }),
            borderColor: 'rgb(255, 107, 107)',
            backgroundColor: 'rgba(255, 107, 107, 0.1)',
            tension: 0.1
        });
    }
    
    if (tfjsWebglResults.length > 0) {
        performanceChart.data.datasets.push({
            label: 'TensorFlow.js WebGL',
            data: sizes.map(size => {
                const result = tfjsWebglResults.find(r => r.matrixSize === size);
                return result ? result.avgTime : null;
            }),
            borderColor: 'rgb(255, 165, 0)',
            backgroundColor: 'rgba(255, 165, 0, 0.1)',
            tension: 0.1
        });
    }
    
    if (tfjsCpuResults.length > 0) {
        performanceChart.data.datasets.push({
            label: 'TensorFlow.js CPU',
            data: sizes.map(size => {
                const result = tfjsCpuResults.find(r => r.matrixSize === size);
                return result ? result.avgTime : null;
            }),
            borderColor: 'rgb(255, 193, 7)',
            backgroundColor: 'rgba(255, 193, 7, 0.1)',
            tension: 0.1
        });
    }
    
    performanceChart.update();
    
    // Update GFLOPS chart
    gflopsChart.data.labels = sizes.map(s => `${s}x${s}`);
    gflopsChart.data.datasets = [];
    
    if (webgpuResults.length > 0) {
        gflopsChart.data.datasets.push({
            label: 'WebGPU',
            data: sizes.map(size => {
                const result = webgpuResults.find(r => r.matrixSize === size);
                return result ? result.gflops : null;
            }),
            backgroundColor: 'rgba(102, 126, 234, 0.8)'
        });
    }
    
    if (tfjsResults.length > 0) {
        gflopsChart.data.datasets.push({
            label: 'TensorFlow.js WebGPU',
            data: sizes.map(size => {
                const result = tfjsResults.find(r => r.matrixSize === size);
                return result ? result.gflops : null;
            }),
            backgroundColor: 'rgba(255, 107, 107, 0.8)'
        });
    }
    
    if (tfjsWebglResults.length > 0) {
        gflopsChart.data.datasets.push({
            label: 'TensorFlow.js WebGL',
            data: sizes.map(size => {
                const result = tfjsWebglResults.find(r => r.matrixSize === size);
                return result ? result.gflops : null;
            }),
            backgroundColor: 'rgba(255, 165, 0, 0.8)'
        });
    }
    
    if (tfjsCpuResults.length > 0) {
        gflopsChart.data.datasets.push({
            label: 'TensorFlow.js CPU',
            data: sizes.map(size => {
                const result = tfjsCpuResults.find(r => r.matrixSize === size);
                return result ? result.gflops : null;
            }),
            backgroundColor: 'rgba(255, 193, 7, 0.8)'
        });
    }
    
    gflopsChart.update();
    
    // Update comparison chart for matched sizes
    const matchedSizes = sizes.filter(size => 
        webgpuResults.some(r => r.matrixSize === size) && 
        tfjsResults.some(r => r.matrixSize === size)
    );
    
    if (matchedSizes.length > 0) {
        comparisonChart.data.labels = matchedSizes.map(s => `${s}x${s}`);
        comparisonChart.data.datasets = [
            {
                label: 'WebGPU',
                data: matchedSizes.map(size => {
                    const result = webgpuResults.find(r => r.matrixSize === size);
                    return result ? result.avgTime : null;
                }),
                backgroundColor: 'rgba(102, 126, 234, 0.8)'
            },
            {
                label: 'TensorFlow.js',
                data: matchedSizes.map(size => {
                    const result = tfjsResults.find(r => r.matrixSize === size);
                    return result ? result.avgTime : null;
                }),
                backgroundColor: 'rgba(255, 107, 107, 0.8)'
            }
        ];
        comparisonChart.update();
    }
}

function updateCurrentBenchmark(message, status) {
    const element = document.getElementById('currentBenchmark');
    element.className = `current-benchmark ${status}`;
    element.innerHTML = `<p>${message}</p>`;
}

function logMessage(message, type = 'info') {
    const logOutput = document.getElementById('logOutput');
    const timestamp = new Date().toLocaleTimeString();
    const entry = document.createElement('div');
    entry.className = `log-entry log-${type}`;
    entry.innerHTML = `<span class="timestamp">[${timestamp}]</span> ${message}`;
    logOutput.appendChild(entry);
    logOutput.scrollTop = logOutput.scrollHeight;
}

function exportResults() {
    const exportData = {
        timestamp: new Date().toISOString(),
        userAgent: navigator.userAgent,
        results: allResults,
        systemInfo: {
            webgpu: webgpuBenchmark ? 'available' : 'unavailable',
            tfjs: tfjsBenchmark ? tfjsBenchmark.backend : 'unavailable'
        }
    };
    
    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `webgpu-tfjs-benchmark-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    
    logMessage('Results exported successfully', 'success');
}