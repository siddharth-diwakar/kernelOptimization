import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, size, block_size: tl.constexpr):
    block_start = tl.program_id(0) * block_size
    offsets = block_start + tl.arange(0, block_size)
    in_bounds = offsets < size

    x = tl.load(x_ptr + offsets, mask=in_bounds, other=0)
    y = tl.load(y_ptr + offsets, mask=in_bounds, other=0)
    tl.store(out_ptr + offsets, x + y, mask=in_bounds)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("Run this example on a Linux machine with a supported NVIDIA GPU.")

    x = torch.arange(10, device="cuda", dtype=torch.float32)
    y = 3 - 2 * x
    output = torch.empty_like(x)

    # Two programs cover offsets 0–7 and 8–15. The mask keeps offsets 0–9.
    block_size = 8
    grid = (triton.cdiv(x.numel(), block_size),)
    add_kernel[grid](x, y, output, x.numel(), block_size, num_warps=1)

    torch.testing.assert_close(output, x + y, atol=0, rtol=0)
    print(output.cpu())
    print("Vector-add check passed.")
