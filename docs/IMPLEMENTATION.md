# 提交源码实现核查

以下为当前归档静态阅读结果，不是设备性能测试或作者贡献认定。核心依据为各算子的 `op_host/*_tiling.cpp` 与 `op_kernel/*.h`。

## ConcatD：实际代码与面试要点

- Host：`operators/01_ConcatD/op_host/concat_d_tiling.cpp`。处理负 axis、维度与类型校验；计算 `innerBytes`、`segmentBytes`、`rowBytes`、`totalBytes`。
- 核间：`neededCores = ceil(totalBytes / 32)`，`usedCores = max(1, min(neededCores, availCores))`，`bytesPerCore = align_up(ceil(totalBytes / usedCores), 32)`；末核通过总长度截断。并非简单按 outer 均分。
- 核内：`tileBytes = min(32768, floor(ubBytes / 4 / 32) * 32)`，单位字节。该取值是源码策略，不是经过本次参数搜索得到的最优值。
- Kernel：`operators/01_ConcatD/op_kernel/concat_d.h`。通过 `pos / rowBytes` 和 `pos % rowBytes` 确定输出分组及组内偏移，扫描 `segmentBytes` 找到输入，`sourceOffset = row * segmentSize + col - prefix`。
- 尾段：每次长度同时受输入拼接段剩余、当前核范围和 `tileBytes` 限制。`DataCopyExtParams{1, n, 0, 0, 0}` 中 n 为字节数；`DataCopyPad` 搬运有效长度。
- **双缓冲没有实现**：`TQueBind<TPosition::VECIN, TPosition::VECOUT, 1>`，`pipe_.InitBuffer(queue_, 1, tileBytes + 32)`；每次写回之后 `PipeBarrier<PIPE_MTE3>()`，再释放。不能将队列使用写成 Double Buffer 成果。
- 后续实验方向（尚未实现/验证）：增加安全流水重叠、降低 segment 扫描与小块搬运开销、对不同 Shape 进行策略选择；用 NPU Profiling 确认瓶颈。

## 其他算子

### ConfusionTransposeD

逐字节地址映射及标量 gather；4096B UB 临时块；DataCopyPad 连续写出。

核间策略：单核。源码：[Tiling](../operators/02_ConfusionTransposeD/op_host/confusion_transpose_d_tiling.cpp) / [Kernel](../operators/02_ConfusionTransposeD/op_kernel/confusion_transpose_d.h)。

### CtcLossV2

对数域前向动态规划；两行状态及向量 Exp/Ln 等计算；单核控制写入。

核间策略：单核。源码：[Tiling](../operators/03_CtcLossV2/op_host/ctc_loss_v2_tiling.cpp) / [Kernel](../operators/03_CtcLossV2/op_kernel/ctc_loss_v2.h)。

### LayerNormV3

FP32 Welford 路径；FP16/BF16 分类型中间舍入；均值、方差、归一化与仿射变换。

核间策略：单核。源码：[Tiling](../operators/04_LayerNormV3/op_host/layer_norm_v3_tiling.cpp) / [Kernel](../operators/04_LayerNormV3/op_kernel/layer_norm_v3.h)。

### MultilabelMarginLoss

正 hinge margin 搜索、标量累加及输出缓存刷新。

核间策略：单核。源码：[Tiling](../operators/05_MultilabelMarginLoss/op_host/multilabel_margin_loss_tiling.cpp) / [Kernel](../operators/05_MultilabelMarginLoss/op_kernel/multilabel_margin_loss.h)。

### PadV3Grad

以输出为中心 gather；按 reflect/edge/symmetric/circular/constant 模式映射并累加梯度。

核间策略：单核。源码：[Tiling](../operators/06_PadV3Grad/op_host/pad_v3_grad_tiling.cpp) / [Kernel](../operators/06_PadV3Grad/op_kernel/pad_v3_grad.h)。

### PReluGradUpdate

FP32 标量中间计算、按输出类型舍入；DataCache 刷新。

核间策略：单核。源码：[Tiling](../operators/07_PReluGradUpdate/op_host/p_relu_grad_update_tiling.cpp) / [Kernel](../operators/07_PReluGradUpdate/op_kernel/p_relu_grad_update.h)。

### QuantUpdateScatter

先复制 var，再按索引更新；量化、舍入与 int8 写回；单写者避免缓存冲突。

核间策略：单核。源码：[Tiling](../operators/08_QuantUpdateScatter/op_host/quant_update_scatter_tiling.cpp) / [Kernel](../operators/08_QuantUpdateScatter/op_kernel/quant_update_scatter.h)。

### StridedSliceGrad

处理切片 mask、正负步长与坐标映射；64B 对齐的输出区间切分，按规模确定核数。

核间策略：条件多核。源码：[Tiling](../operators/09_StridedSliceGrad/op_host/strided_slice_grad_tiling.cpp) / [Kernel](../operators/09_StridedSliceGrad/op_kernel/strided_slice_grad.h)。

### SyncBatchNormGatherStats

统计量和运行均值/方差更新；Newton 逆平方根及补偿计算；参考精度舍入。

核间策略：单核。源码：[Tiling](../operators/10_SyncBatchNormGatherStats/op_host/sync_batch_norm_gather_stats_tiling.cpp) / [Kernel](../operators/10_SyncBatchNormGatherStats/op_kernel/sync_batch_norm_gather_stats.h)。

## StridedSliceGrad 的额外说明

Host 在输出元素数不超过 2048 时选择单核，否则使用约 8192 个元素作为初步任务粒度，逻辑核数限制为 32，再按 64B 缓存行对齐计算实际核数；这里没有通过平台 API 查询可用核数。不能据此声称在任意芯片上均已验证。该提交的最终评测状态也尚未提供。

## 性能判断

十个工程中 8 个 Host Tiling 固定 `SetBlockDim(1)`；ConcatD 与 StridedSliceGrad 具有条件多核切分。多数实现偏正确性优先。标量 GM 读写、单核策略、同步及小块搬运可能影响性能，具体瓶颈须通过实测确认。
