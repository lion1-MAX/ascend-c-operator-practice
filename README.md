# Ascend C Operator Practice | 昇腾 AI 算子开发实践

基于 CANNJudge 竞赛提交工程的自定义算子开发与复盘仓库。包含 **10 个算子工程**，涵盖张量布局、梯度计算、损失函数、归一化和量化更新。使用 Ascend C / C++、CMake 及 Python 参考实现。

> 这些工程来自第十一届华为 ICT 大赛昇腾 AI 算子开发赛道的提交归档，开发过程使用了 AI 辅助。竞赛模板、测试框架与提交源码均原样保留。不是华为官方仓库，也不代表所有代码由本人独立编写。当前为个人复盘版本，未核实赛事公开发布许可前请保持仓库私有。

## 算子目录

| # | 算子 | 功能 | 源码特点 | 核间策略 |
|---|---|---|---|---|
| 01 | [ConcatD](operators/01_ConcatD/) | 张量拼接 | 按输出字节区间多核切分；uint8_t 原始位拷贝；DataCopyPad 非对齐搬运；单队列单缓冲。 | 多核 |
| 02 | [ConfusionTransposeD](operators/02_ConfusionTransposeD/) | 变形与转置 | 逐字节地址映射及标量 gather；4096B UB 临时块；DataCopyPad 连续写出。 | 单核 |
| 03 | [CtcLossV2](operators/03_CtcLossV2/) | CTC 序列损失 | 对数域前向动态规划；两行状态及向量 Exp/Ln 等计算；单核控制写入。 | 单核 |
| 04 | [LayerNormV3](operators/04_LayerNormV3/) | 层归一化 | FP32 Welford 路径；FP16/BF16 分类型中间舍入；均值、方差、归一化与仿射变换。 | 单核 |
| 05 | [MultilabelMarginLoss](operators/05_MultilabelMarginLoss/) | 多标签间隔损失 | 正 hinge margin 搜索、标量累加及输出缓存刷新。 | 单核 |
| 06 | [PadV3Grad](operators/06_PadV3Grad/) | 填充反向传播 | 以输出为中心 gather；按 reflect/edge/symmetric/circular/constant 模式映射并累加梯度。 | 单核 |
| 07 | [PReluGradUpdate](operators/07_PReluGradUpdate/) | PReLU 梯度更新 | FP32 标量中间计算、按输出类型舍入；DataCache 刷新。 | 单核 |
| 08 | [QuantUpdateScatter](operators/08_QuantUpdateScatter/) | 量化索引更新 | 先复制 var，再按索引更新；量化、舍入与 int8 写回；单写者避免缓存冲突。 | 单核 |
| 09 | [StridedSliceGrad](operators/09_StridedSliceGrad/) | 步长切片反向传播 | 处理切片 mask、正负步长与坐标映射；64B 对齐的输出区间切分，按规模确定核数。 | 条件多核 |
| 10 | [SyncBatchNormGatherStats](operators/10_SyncBatchNormGatherStats/) | 同步 BN 统计量合并 | 统计量和运行均值/方差更新；Newton 逆平方根及补偿计算；参考精度舍入。 | 单核 |

## 代表项目：ConcatD

以输出连续字节空间为任务划分单位，使用 32B 对齐核间边界。Host 计算每个输入的拼接段长度、每核字节数及 Tile 容量；Kernel 将输出偏移反解为输入索引及源偏移，再通过 DataCopyPad 搬入和搬出 UB。当前归档为**单缓冲**，不声称实现双缓冲。

已提供的评测截图显示提交 1332373 为 Pass，五个公开测试点错误占比均为 0.00%，平均耗时 5.458 μs；平台五点平均最优耗时 3.514 μs。平台最优值并未证实是 CANN 内置算子基准。详见 [性能记录](docs/BENCHMARKS.md) 和 [实现核查](docs/IMPLEMENTATION.md)。

## 工程结构

```text
operators/               # 十个互相独立的原始算子工程
  01_ConcatD/
    op_host/             # 定义、InferShape、Tiling
    op_kernel/           # Kernel 入口、实现及 Tiling 数据结构
    examples/            # NPU 调用示例
    samples/             # 公开首个测试点与参考实现
    tests/ut/            # 原始 UT 框架
    build.sh
    CMakeLists.txt
    README.md
  ...
benchmarks/              # 已知性能数据 CSV
scripts/verify_archive.py # 核对原始源码 SHA-256
docs/                   # 实现核查、来源及验证范围
```

## 构建与调测

按照各工程原 README，使用 Linux、CANN 9.0.0 或 9.1.0 及匹配的工具链/设备。Python 参考实现依算子需要 NumPy、ml_dtypes、PyTorch 或 TensorFlow（使用独立环境，版本按目标环境核对）。

```bash
source /path/to/cann/set_env.sh
cd operators/01_ConcatD
bash build.sh -j4
# 有可用 NPU 时，运行公开首个测试点：
DEVICE_ID=0 bash build.sh -j4 -e
```

本地 UT 的 GoogleTest、nlohmann/json、tikicpulib 等依赖与测试限制请阅读各算子原 README。不要将模板 UT 执行成功视为完整数值测试通过。

在仓库根目录核对归档内容（仅需 Python 3）：

```bash
python3 scripts/verify_archive.py
```

## 评测与边界

- ConcatD 的 Pass 与五个公开耗时来自用户提供的评测截图。
- 其余提交仅归档源码；用户此前报告前八题通过，但未提供各提交的独立评测凭证。第九、第十题状态未核实。
- 本次整理未进行 CANN/NPU 编译、设备运行、完整数值验证或新的性能测试。
- 未添加未经验证的加速比、官方基准对比、独立开发声明或开源许可证。

## 文档

[实现核查](docs/IMPLEMENTATION.md) · [性能记录](docs/BENCHMARKS.md) · [来源与发布限制](docs/PROVENANCE.md) · [静态验收](docs/VALIDATION.md)
