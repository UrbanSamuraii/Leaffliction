#!/usr/bin/env python3
import torch


def gpu_check():
    if torch.cuda.is_available():
        print("✅ GPU detected!")
        print("Device Name:", torch.cuda.get_device_name(0))
        print("Number of GPUs:", torch.cuda.device_count())
        # Simple test: move a tensor to GPU
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = x @ y  # matrix multiplication on GPU
        print("GPU computation successful! Result shape:", z.shape)
    else:
        print("❌ No GPU detected. Running on CPU.")


if __name__ == "__main__":
    gpu_check()
