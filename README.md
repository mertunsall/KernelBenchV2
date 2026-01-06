# KernelBench Harder: Advanced GPU Kernel Optimization Benchmark

An extended and more challenging version of [KernelBench](https://github.com/ScalingIntelligence/KernelBench), designed to test advanced GPU kernel engineering skills with modern deep learning operations.

## 🎯 Overview

KernelBench Harder builds upon the original KernelBench with significantly more challenging problems covering cutting-edge GPU kernel optimization techniques. While the original benchmark focuses on standard neural network operations, this version introduces:

- **Advanced attention mechanisms** (FlashAttention, GQA, MQA, Block-sparse)
- **Modern architectural patterns** (SwiGLU, RMSNorm, RoPE, ALiBi)
- **Quantization & mixed-precision** (INT8, FP8, dynamic quantization)
- **Sparse operations** (Sparse matmul, block-sparse attention, CSR formats)
- **Advanced fusion** (Multi-stage pipelines, memory-efficient patterns)
- **Gradient computation** (Fused backward passes, optimizer kernels)
- **Dynamic operations** (MoE routing, variable-length sequences, paged attention)

## 📊 Benchmark Structure

### Level 1: Advanced Single Kernels (20 problems)
High-complexity single-kernel operations requiring deep optimization expertise:
- FlashAttention-2, Grouped-Query Attention, Multi-Query Attention
- RoPE (Rotary Position Embeddings), ALiBi position bias
- RMSNorm, SwiGLU activation
- Sparse matrix operations (CSR format)
- INT8/FP8 quantization with dequantization
- Segmented reductions, Top-K selection
- Block-sparse attention patterns
- Paged attention with KV cache
- MoE top-k routing
- Warp-level reduction primitives

### Level 2: Complex Fusion Patterns (20 problems)
Multi-operation fusion requiring sophisticated memory optimization:
- Fused multi-head attention (QKV proj + attention + output)
- RMSNorm + QKV + RoPE fusion
- LayerNorm + Residual + Dropout
- SwiGLU FFN with residual
- Attention backward pass fusion
- MoE routing + computation + combination
- Window attention with shifts (Swin)
- Cross-attention with KV caching
- Gradient clipping + AdamW optimizer
- Causal masking with on-the-fly generation
- INT8 dequant + activation + quant pipelines

### Level 3: Complete Architectural Patterns (15 problems)
Full transformer blocks and model components:
- GPT-style transformer block (pre-LN, causal attention, GELU FFN)
- LLaMA transformer block (RMSNorm, GQA, SwiGLU, RoPE)
- MoE transformer block (expert routing and computation)
- Vision Transformer blocks
- Cross-attention for encoder-decoder models
- Diffusion U-Net blocks
- State-space models (Mamba-style)

### Level 4: State-of-the-Art Optimizations (10 problems)
Production-grade optimization techniques:
- FlashAttention-2 with backward pass
- Paged attention (vLLM-style)
- Continuous batching for inference
- Speculative decoding
- FP8 training pipelines
- Ring attention for long sequences
- Fused multi-layer operations
- Activation checkpointing strategies

### Level 5: Research-Level Challenges (10 problems)
Cutting-edge research problems:
- Custom sparse attention patterns
- Efficient long-context mechanisms (>100K tokens)
- Novel quantization schemes
- Multi-GPU fusion patterns
- Graph neural network kernels
- Custom backward pass optimizations
- Numerical stability challenges
- Hardware-specific optimizations (tensor cores, warp specialization)

## 🔥 Key Differences from Original KernelBench

| Aspect | Original KernelBench | KernelBench Harder |
|--------|---------------------|-------------------|
| **Focus** | Standard NN ops | Advanced modern architectures |
| **Attention** | Basic scaled dot-product | FlashAttention, GQA, MQA, sparse patterns |
| **Normalization** | LayerNorm, BatchNorm | RMSNorm, online normalization |
| **Activations** | ReLU, GELU, Sigmoid | SwiGLU, specialized gates |
| **Fusion Complexity** | 2-3 ops | Multi-stage pipelines (5+ ops) |
| **Memory Patterns** | Regular access | Irregular, sparse, dynamic |
| **Precision** | FP32 | INT8, FP8, mixed precision |
| **Compute Patterns** | Dense | Sparse, dynamic, conditional |
| **Backward Pass** | Not included | Fused gradient computation |
| **Position Encodings** | Basic | RoPE, ALiBi, learned |
| **Architecture Patterns** | ResNet, VGG | GPT, LLaMA, MoE, ViT |

## 🎓 Learning Objectives

This benchmark tests your ability to:

1. **Memory Optimization**
   - Minimize global memory transactions
   - Optimize shared memory usage
   - Exploit L1/L2 cache effectively
   - Implement tiling strategies

2. **Compute Optimization**
   - Maximize arithmetic intensity
   - Utilize tensor cores efficiently
   - Optimize warp-level operations
   - Balance compute vs memory bottlenecks

3. **Fusion Techniques**
   - Identify fusion opportunities
   - Implement multi-stage kernels
   - Minimize intermediate storage
   - Optimize producer-consumer patterns

4. **Advanced Patterns**
   - Handle irregular memory access
   - Optimize sparse computations
   - Implement dynamic control flow
   - Support variable-length sequences

5. **Numerical Stability**
   - Implement numerically stable algorithms
   - Handle quantization carefully
   - Manage precision trade-offs
   - Avoid catastrophic cancellation

## 🔧 Technical Challenges

### Memory-Bound Operations
- Online softmax (single-pass computation)
- Fused normalization layers
- Activation checkpointing
- KV cache management

### Compute-Bound Operations
- Matrix multiplication variants
- Attention score computation
- FFN transformations
- Expert computation in MoE

### Irregular Operations
- Sparse matrix operations
- Segmented reductions
- Dynamic routing (MoE)
- Variable-length batching

### Precision & Quantization
- INT8/FP8 arithmetic
- Dynamic quantization
- Mixed-precision training
- Dequantization fusion

## 📈 Difficulty Progression

**Level 1** → Individual advanced kernels requiring specialized knowledge
**Level 2** → Multi-kernel fusion demanding memory hierarchy understanding
**Level 3** → Full architectural blocks requiring end-to-end optimization
**Level 4** → Production systems with real-world constraints
**Level 5** → Research frontiers pushing hardware limits

## 🚀 Expected Speedups

Target speedup ranges compared to naive PyTorch implementations:

- **Level 1**: 2-10x (individual kernel optimization)
- **Level 2**: 3-15x (fusion benefits)
- **Level 3**: 5-20x (architectural optimization)
- **Level 4**: 10-50x (system-level optimization)
- **Level 5**: 20-100x+ (research-grade optimization)

## 💡 Optimization Techniques Tested

1. **Tiling & Blocking**: Partition work for cache efficiency
2. **Warp-level Primitives**: Shuffle, reduce, cooperative groups
3. **Shared Memory Banking**: Avoid bank conflicts
4. **Register Blocking**: Maximize register utilization
5. **Vectorization**: SIMD and vector memory ops
6. **Pipeline Overlapping**: Hide latency with computation
7. **Occupancy Tuning**: Balance threads vs registers/shared memory
8. **Tensor Core Usage**: Leverage specialized hardware
9. **Asynchronous Operations**: Overlap data movement
10. **Custom Load/Store**: Optimize memory access patterns

## 🎯 Target Audience

- **GPU Kernel Engineers**: Testing production optimization skills
- **ML Systems Researchers**: Exploring new fusion opportunities
- **Performance Engineers**: Benchmarking optimization techniques
- **LLM Infrastructure Teams**: Optimizing serving workloads
- **Hardware-Software Co-designers**: Understanding bottlenecks

## 📚 Problem Categories

### Attention Mechanisms (25%)
- FlashAttention variants
- Sparse attention patterns
- Paged attention
- Cross-attention
- Window attention

### Normalization & Activation (15%)
- RMSNorm
- Online normalization
- Fused activation functions
- SwiGLU and variants

### Matrix Operations (20%)
- Sparse matmul
- Quantized matmul
- Batched operations
- Custom GEMM variants

### Complete Blocks (20%)
- Transformer layers
- MoE blocks
- Vision transformer components

### Advanced Patterns (20%)
- Gradient computation
- Optimizer steps
- Dynamic batching
- Custom kernels

## 🔬 Research Relevance

Problems are inspired by recent research and production systems:
- FlashAttention (Dao et al., 2022-2024)
- LLaMA architecture (Meta, 2023)
- Grouped-Query Attention (Ainslie et al., 2023)
- vLLM Paged Attention (Kwon et al., 2023)
- FP8 training (NVIDIA, 2023)
- Mixture of Experts (Switch Transformers, GShard)

## 📖 Usage

Each problem provides:
- `Model` class with the reference PyTorch implementation
- `get_inputs()` function for generating test inputs
- `get_init_inputs()` for model initialization parameters
- Docstrings explaining optimization challenges

Your task: Write CUDA/Triton kernels that match the functionality while achieving maximum speedup.

## 🏆 Success Metrics

Problems are evaluated on:
1. **Correctness**: Exact match with reference implementation
2. **Performance**: Speedup vs PyTorch baseline
3. **Memory**: Peak memory usage
4. **Scalability**: Performance across batch sizes and sequence lengths

## 🔮 Future Extensions

Potential additions:
- Level 6: Multi-GPU patterns (ring reduce, tensor parallel)
- Graph neural network kernels
- 3D attention for video/molecules
- Custom hardware backends (TPU, NPU)
- Energy efficiency metrics

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

Built upon [KernelBench](https://github.com/ScalingIntelligence/KernelBench) by Stanford Scaling Intelligence Lab.

Inspired by modern LLM architectures and production serving systems.

---

**Note**: This benchmark is designed to be challenging. Even experienced kernel engineers may find Level 4-5 problems difficult. The goal is to push the boundaries of GPU kernel optimization.
