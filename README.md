Fused Add + RMSNorm in Triton
A Triton GPU kernel that combines residual addition and RMSNorm in a single launch.

On a Tesla T4 with a 1024 × 4096 FP32 tensor, the fused kernel took 213 µs versus 362 µs for separate Triton kernels. It was faster than torch.compile on five of six tested shapes.

Open [triton_colab_starter.ipynb](triton_colab_starter.ipynb) in Google Colab, select a GPU runtime, and run all cells.