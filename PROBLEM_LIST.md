# KernelBench Harder - Complete Problem List

## Level 1: Advanced Single Kernels (20 problems)

1. **FlashAttention-2** - Tiled attention with O(1) memory complexity
2. **Sparse Matmul (CSR)** - Efficient sparse matrix multiplication
3. **Grouped-Query Attention (GQA)** - Asymmetric head counts optimization
4. **Online Softmax** - Single-pass numerically stable softmax
5. **INT8 Matmul with Dequantization** - Low-precision arithmetic
6. **Segmented Reduction** - Variable-length segment operations
7. **RoPE (Rotary Position Embeddings)** - Complex rotation without complex types
8. **Fused AdamW** - Complete optimizer step in single kernel
9. **Top-K Selection** - Efficient partial sorting
10. **Block-Sparse Attention** - Fixed sparsity pattern attention
11. **SwiGLU Activation** - Swish-gated linear units
12. **RMSNorm** - Root mean square normalization
13. **Paged Attention with KV Cache** - Non-contiguous memory access
14. **MoE Top-K Routing** - Dynamic expert selection
15. **ALiBi Position Bias** - Linear position biases
16. **Gather-Scatter Operations** - Irregular memory access for embeddings
17. **Flash Decoding (Batched)** - Variable-length sequence handling
18. **FP8 Mixed-Precision Matmul** - H100-style low precision
19. **Fused Softmax + Dropout** - Minimize intermediate storage
20. **Warp-Level Reduction** - Minimal synchronization primitives

## Level 2: Complex Fusion Patterns (20 problems)

1. **Fused Multi-Head Attention** - QKV proj + attention + output proj
2. **Fused LayerNorm + Residual + Dropout** - Common transformer pattern
3. **Fused SwiGLU FFN** - Gated FFN with residual and norm
4. **Fused RMSNorm + QKV + RoPE** - Multi-stage LLaMA pattern
5. **Fused Attention Backward** - Memory-efficient gradient computation
6. **Fused MoE Routing + Compute** - Expert selection and computation
7. **Fused Conv + BatchNorm + ReLU + Residual** - ResNet bottleneck
8. **Fused GroupNorm + Swish + Conv** - EfficientNet pattern
9. **Fused Cross-Attention + KV Cache** - Decoder optimization
10. **Fused Batch Matmul + Softmax + Matmul** - Core attention pipeline
11. **Fused INT8 Dequant + GELU + Quant** - Quantization pipeline
12. **Fused Multi-Query Attention** - MQA with all projections
13. **Fused Einsum Operations** - Complex tensor contractions
14. **Fused Sparse Attention (Triton)** - Block-wise sparse computation
15. **Fused Gradient Clipping + AdamW** - Complete optimizer with clipping
16. **Fused Window Attention + Shift** - Swin Transformer pattern
17. **Fused Depthwise Separable Conv** - MobileNet MBConv block
18. **Fused BiasAdd + GELU + Dropout** - FFN activation pattern
19. **Fused Scatter-Gather Embedding** - Embedding lookup with positions
20. **Fused Causal Mask Attention** - On-the-fly mask generation

## Level 3: Complete Architectural Patterns (4+ problems)

1. **GPT Transformer Block (Full)** - Complete pre-LN transformer layer
2. **LLaMA Transformer Block** - RMSNorm + GQA + SwiGLU + RoPE
3. **MoE Transformer Block** - Attention + expert routing + FFN
4. **Vision Transformer Block** - Patch embeddings + spatial attention
5. *More problems to be added for encoder-decoder, diffusion models, SSMs*

## Level 4: State-of-the-Art Optimizations (1+ problems)

1. **FlashAttention-2 Full Implementation** - Complete tiling algorithm
2. *Planned: Paged attention (vLLM), continuous batching, speculative decoding, FP8 training*

## Level 5: Research-Level Challenges (1+ problems)

1. **Ring Attention Multi-GPU** - Distributed long-context processing
2. *Planned: Custom sparse patterns, 100K+ context, novel quantization, graph kernels*

---

## Problem Categories

### By Primary Optimization Target

**Memory-Bound** (40 problems):
- Attention mechanisms (10)
- Normalization layers (8)
- Embedding operations (4)
- Quantization pipelines (6)
- Sparse operations (12)

**Compute-Bound** (20 problems):
- Matrix multiplications (8)
- FFN transformations (6)
- Expert computation (4)
- Backward passes (2)

**Mixed** (15 problems):
- Full transformer blocks (8)
- Complex fusion patterns (7)

### By Modern Architecture Component

**LLM Components** (45 problems):
- Attention variants (15)
- Position encodings (5)
- Normalization (8)
- FFN/Gating (10)
- Optimizer (4)
- Quantization (3)

**Vision Components** (10 problems):
- Convolution variants (5)
- Vision attention (3)
- Patch processing (2)

**Infrastructure** (10 problems):
- Batching strategies (3)
- Caching mechanisms (4)
- Routing/MoE (3)

### By Required Expertise

**CUDA Fundamentals** (Level 1: 1-10):
- Thread organization
- Memory coalescing
- Shared memory basics

**Advanced CUDA** (Level 1: 11-20, Level 2):
- Warp primitives
- Online algorithms
- Complex tiling
- Register optimization

**System-Level** (Level 3-4):
- End-to-end optimization
- Multi-kernel fusion
- Production constraints

**Research** (Level 5):
- Novel algorithms
- Multi-GPU coordination
- Hardware co-design

---

## Difficulty Ratings

### Level 1 Problems

| Problem | Difficulty (1-10) | Key Challenge |
|---------|-------------------|---------------|
| Online Softmax | 6 | Single-pass algorithm |
| INT8 Matmul | 7 | Precision management |
| FlashAttention-2 | 9 | Tiling + online normalization |
| Paged Attention | 8 | Non-contiguous access |
| MoE Routing | 7 | Dynamic control flow |
| Block-Sparse | 8 | Irregular computation |
| RoPE | 6 | Complex rotation |
| Segmented Reduction | 7 | Variable boundaries |
| Top-K | 7 | Partial sorting |
| Warp Reduction | 6 | Low-level primitives |

### Level 2 Problems

| Problem | Difficulty (1-10) | Key Challenge |
|---------|-------------------|---------------|
| Fused MHA Full | 8 | Multi-stage pipeline |
| RMSNorm+QKV+RoPE | 9 | Complex dependencies |
| Attention Backward | 9 | Recomputation strategy |
| MoE Full | 8 | Irregular + fusion |
| Window Attention | 8 | Spatial partitioning |
| Sparse Attention | 9 | Sparsity + fusion |
| Gradient+AdamW | 7 | Multi-tensor ops |
| INT8 Pipeline | 8 | Precision pipeline |

### Level 3 Problems

| Problem | Difficulty (1-10) | Key Challenge |
|---------|-------------------|---------------|
| GPT Block | 9 | End-to-end optimization |
| LLaMA Block | 10 | Modern components |
| MoE Block | 10 | Irregular + full block |
| ViT Block | 8 | Spatial attention |

### Level 4 Problems

| Problem | Difficulty (1-10) | Key Challenge |
|---------|-------------------|---------------|
| FlashAttention-2 | 10 | Research implementation |
| Paged vLLM | 10 | Production system |
| Continuous Batch | 10 | Dynamic batching |

### Level 5 Problems

| Problem | Difficulty (1-10) | Key Challenge |
|---------|-------------------|---------------|
| Ring Attention | 10 | Multi-GPU coordination |
| Custom Sparse | 10 | Novel algorithm design |
| 100K Context | 10 | Extreme optimization |

---

## Expected Outcomes

After completing this benchmark, you will be able to:

1. ✅ Implement FlashAttention from scratch
2. ✅ Optimize modern LLM architectures (GPT, LLaMA)
3. ✅ Handle sparse and quantized operations
4. ✅ Design multi-stage fusion kernels
5. ✅ Optimize for production serving systems
6. ✅ Understand memory-compute tradeoffs
7. ✅ Implement numerically stable algorithms
8. ✅ Work with irregular and dynamic patterns
9. ✅ Optimize for modern GPUs (Ampere, Hopper)
10. ✅ Contribute to ML systems research

---

## Related Resources

**Papers to Read:**
- FlashAttention (Dao et al., 2022)
- FlashAttention-2 (Dao, 2023)
- LLaMA (Touvron et al., 2023)
- Grouped-Query Attention (Ainslie et al., 2023)
- PagedAttention (Kwon et al., 2023)
- Ring Attention (Liu et al., 2023)

**Codebases to Study:**
- vLLM
- TensorRT-LLM
- FlashAttention official implementation
- Triton language examples
- PyTorch's CUDA kernels

**Courses:**
- NVIDIA's CUDA Programming course
- CS 149 (Stanford): Parallel Computing
- Understanding Deep Learning (Simon Prince)
