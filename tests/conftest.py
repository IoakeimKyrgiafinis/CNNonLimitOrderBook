import os

# Tests run on CPU only (the GPU may be busy with real training runs).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
