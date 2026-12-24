# 参考资源说明（REFERENCE）

本文件如实披露【2026 秋季启元人工智能大赛】「InfiniTrain 小型视觉模型训练支持」赛题在设计与实现过程中参考的全部公开学术论文、框架接口文档与基础库规范。所有提交至 `InfiniTrain` 的视觉算子 CPU/CUDA Kernel、Autograd Function、Module、优化器融合 Kernel、数据集管线、DDP 适配及验证脚本均为本人独立编写与验证，运行时不调用 PyTorch 或其他外部深度学习框架。

---

## 参考资源 1：PyTorch `torch.nn` 官方文档与算子语义定义

1. **参考开源项目/资源名称**：PyTorch (`torch.nn`、`torch.optim.SGD`、`torch.nn.parallel.DistributedDataParallel`)
2. **参考资源链接**：
   - https://docs.pytorch.org/docs/stable/nn.html
   - https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
   - https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
   - https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/batchnorm.py
3. **参考的具体内容**：
   - 算子接口参数与数学定义：`Conv2d`（stride/padding/groups/bias 与 Kaiming Uniform 默认初始化）、`BatchNorm2d`（训练态有偏方差归一化、无偏方差 `m/(m-1)` 更新 `running_var`、`num_batches_tracked` 整型 buffer 与 `train()/eval()` 语义）、`MaxPool2d`、`AdaptiveAvgPool2d`（窗口边界 `floor(i*H/H_out)` 至 `ceil((i+1)*H/H_out)`）、`ReLU` / `ReLU6`、`Flatten`、`SGD`（coupled weight decay 与 momentum 公式）及 DDP `broadcast_buffers` 语义。
   - 仅作为接口契约对照与独立进程数值对拍基准（`example/cifar10/verify_resnet18_step.py`、`vision_perf_torch.py`）。
4. **本人的修改与优化说明**：
   - 完全在 InfiniTrain 原生 C++/CUDA 三层架构（`nn::Module` → `autograd::Function` → `Dispatcher` → `kernels::{cpu,cuda}`）内独立从零实现全部前反向 Kernel 与 Autograd 逻辑；
   - 结合 InfiniTrain 框架设计，将布局检查与连续性物化收敛在 `autograd/vision_utils.h` 公共 helper，统一复用 `kernels::cuda::Gemm`、`cub::BlockReduce`、`DispatchCudaFunc` 与 `CudaDeviceGuardImpl` 句柄托管机制。
5. **开源协议类型**：BSD-3-Clause
6. **补充说明**：InfiniTrain C++/CUDA 运行时与测试二进制零依赖 PyTorch。

---

## 参考资源 2：ResNet 与 MobileNetV2 论文及 torchvision 网络结构配置

1. **参考开源项目/资源名称**：Deep Residual Learning (ResNet-18)、MobileNetV2 论文及 `torchvision.models` 结构规范
2. **参考资源链接**：
   - He et al., *Deep Residual Learning for Image Recognition*, arXiv:1512.03385
   - Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, arXiv:1801.04381
   - https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
   - https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py
3. **参考的具体内容**：
   - ResNet-18 CIFAR 适配结构（`3x3, stride=1` Stem，4 个 stage 通道 `[64, 128, 256, 512]` 与步长 `[1, 2, 2, 2]`）与 MobileNetV2 (`width_mult=1.0`, `t/c/n/s` 倒残差配置表)。
   - CIFAR-10 标准归一化均值 `(0.4914, 0.4822, 0.4465)` / 标准差 `(0.2470, 0.2435, 0.2616)` 与 random crop (pad=4) + horizontal flip (p=0.5) 数据增强顺序。
4. **本人的修改与优化说明**：
   - C++ 使用 `example/cifar10/model_specs.h`，Python 使用同目录的 `model_specs.json`。通过 `test_vision_validation.py` 的 `test_model_specs_match_cpp_header` 校验两份配置的一致性。
   - 在 `example/cifar10/dataset.cc` 中使用无状态确定性 SplitMix64 PRNG 按种子、轮次与样本编号确定 CIFAR-10 数据增强，支持恢复相同的样本变换。
5. **开源协议类型**：BSD-3-Clause（`torchvision`）
6. **补充说明**：CIFAR-10 二进制数据集来源于 Alex Krizhevsky 官方发布包（MD5 `c32a1d4ab5d03f1284b67883e8d87530`，通过华为云 MindSpore OBS 镜像下载并校验一致）。

---

## 参考资源 3：InfiniTrain 上游仓库与官方基础数学库

1. **参考开源项目/资源名称**：InfiniTensor/InfiniTrain（基线 `master @ bf8d208`）、NVIDIA CUDA / cuBLAS / cuDNN / CUB / NCCL、Eigen3
2. **参考资源链接**：
   - https://github.com/InfiniTensor/InfiniTrain
   - https://docs.nvidia.com/cuda/
   - https://docs.nvidia.com/deeplearning/cudnn/
3. **参考的具体内容**：
   - 遵循 InfiniTrain 原生代码规范、Dispatcher 注册机制、`DeviceGuardImpl` 句柄托管模式（`docs/device_guard_design.md`）、`Checkpoint` 分布式分片规划（`SavePlanner`/`LoadPlanner`）与 `DistributedDataParallel` 架构；
   - 调用原仓库已引入的 `Eigen3`、`OpenMP`、`CUDA::cudart`、`CUDA::cublas`、`CUB`、`NCCL` 及可选构建项 `cuDNN`（`USE_CUDNN=OFF` 默认关闭）。
4. **本人的修改与优化说明**：
   - 新增视觉全算子 CPU/CUDA 前反向实现（含 CUDA `direct` / 自写 `im2col + kernels::cuda::Gemm` + Depthwise 特化 / 可选 `cuDNN` 三路后端与 fail-fast 校验；cuDNN 路径引入线程局部上下文、`SharedAlgoCache` 与严格 `CUDNN_FMA_MATH` 下的 `FindEx` 选优）；
   - 将 CUDA `BatchNorm2d` 升级为 `float4` 向量化 + 锚点偏移 FP32 内循环 + `double`/`cub::BlockReduce<double>` 归约，向量化 `ReLU`/`ReLU6`，GPU 化 `CrossEntropy` 均值归约，并行化 `MaxPool2d`/`AdaptiveAvgPool2d` CUDA 反向，新增融合优化器 kernel `SGDAccumulateGrad` 与 1-launch 多张量融合 `SGDAccumulateGradMultiTensor`；
   - 泛化框架 Checkpoint 支持 `sgd.momentum.*` 与通用 `TrainerState`（`epoch`/`rng_seed`），扩展 `DistributedDataLoader` 尾批全覆盖模式（`kContiguousShard` / `kInterleavedTailSplit`）与基于 `PackByteBuffers`/`UnpackByteBuffers` 扁平合并通信的 `DistributedDataParallel::BroadcastBuffers()`，修复 `Module::NamedParameters` 对栈上 `Module` 触发 `std::bad_weak_ptr` 以及 `Reducer::RebuildBuckets()` 与 Step-1 并发重叠死锁问题。
5. **开源协议类型**：Apache-2.0（InfiniTrain）、MPL-2.0（Eigen3）、NVIDIA EULA（CUDA/cuDNN/NCCL）
6. **补充说明**：无其他未披露外部参考来源。
