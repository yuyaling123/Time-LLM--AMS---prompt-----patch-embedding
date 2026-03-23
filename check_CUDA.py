import torch
import sys

print("-" * 30)
print(f"Python Path: {sys.executable}")
print(f"PyTorch Version: {torch.__version__}")
print("-" * 30)

if torch.cuda.is_available():
    print("✅ 恭喜！PyTorch 成功检测到了 GPU！")
    print(f"显卡数量: {torch.cuda.device_count()}")
    print(f"显卡型号: {torch.cuda.get_device_name(0)}")
    print(f"当前 CUDA 版本: {torch.version.cuda}")
else:
    print("❌ 悲报：PyTorch 当前无法使用 GPU。")
    print("原因可能是安装了 CPU 版本的 PyTorch，或者驱动不兼容。")
print("-" * 30)
