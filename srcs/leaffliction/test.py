import platform
import multiprocessing

try:
    import torch
    gpu_available = torch.cuda.is_available()
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "No CUDA GPU detected"
except ImportError:
    gpu_available = False
    gpu_name = "PyTorch not installed, cannot detect GPU"

# CPU info
cpu_name = platform.processor()
cpu_cores = multiprocessing.cpu_count()

print("=== System Hardware Info ===")
print(f"CPU: {cpu_name} ({cpu_cores} cores)")
print(f"GPU: {gpu_name}")
print(f"GPU Available: {gpu_available}")
