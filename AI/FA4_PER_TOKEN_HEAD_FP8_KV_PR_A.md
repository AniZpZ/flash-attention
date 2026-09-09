# PR A：FA4 per-token-head FP8 KV reader（历史实现说明）

## 状态

- 记录日期：2026-09-09 状态校正；正文保留为上轮实现的历史记录
- 历史基线：上轮记录引用 `7ec1b10` 和 `agent_space/fa4_pth_review/REVIEW.md` 的修复
- 历史范围：flash-attention fork 内的 FA4/SM100 reader、接口门禁、测试与 microbenchmark
- 当前代码状态：HEAD 为 `7484d4751a4569fb30e5c0604581f1b02ae3df71`，
  当前 checkout 不包含该 PTH 实现和新增测试，不能复用历史“实现/静态检查完成”结论
- 硬件状态：未完成 B200/B300 编译、数值、racecheck 或性能验收
- 后续工作：vLLM page allocation/view、Triton writer、backend wrapper 和 CUDA Graph
  生命周期集成属于 PR B

下文的接口、代码行为与测试记录仅描述历史版本，不能作为当前 checkout 或新设计的
验收依据。最新 RFC 已依据复审反例调整 P 数值方案，新增同 ABI FP32 reader、
误差监测与 GPU 回退要求；恢复历史实现本身不足以满足新设计。
实施以 `AI/FA4_PER_TOKEN_HEAD_FP8_KV_RFC.md` 的 2026-09-09 修订版为准。

## 用户可见接口

`flash_attn.cute.interface._flash_attn_fwd` 新增两个末尾参数：

```python
kv_scale_cache: Optional[torch.Tensor] = None
kv_scale_mode: Optional[str] = None
```

传入 `kv_scale_cache` 且省略 mode 时，mode 自动取 `"per_token_head"`。vLLM PR B
可以直接调用该私有、forward-only serving ABI；本 PR 不扩展训练用 autograd/public
wrapper。

scale tensor 的逻辑 shape 为：

```text
[num_pages, num_kv_heads, 2, 128], FP32
                           0 = K scale
                           1 = V scale
```

reader 允许独立 scale allocation；vLLM PR B 必须使用同一 raw storage 的 page ABI。
整个 tensor 可以来自 raw page allocation 的 strided 零拷贝 view，但每个 head 的
`[2,128]` 必须连续：token stride 为 1、kind stride 为 128；page/head stride 必须
保持 16-byte 对齐，view 起始 storage offset 也必须 16-byte 对齐。kernel 内将其转为
`[token, kind, kv_head, physical_page]`。

接口 fail-fast 约束：

- compute capability major 为 10；不开放 SM11x/SM120/FA3；
- paged KV、page size 128、`D=DV=128`；
- Q/K/V 均为 FP8 E4M3，output 为 BF16；
- 必须提供 FP32 static `q_descale`；不得同时提供 static K/V descale；
- 不支持 MLA/qv、gather KV、block sparse、2CTA 和 fused FP8 output。

feature mode 已加入 compile cache key。未启用 mode 时，原有 FA4 kernel 数值路径保持
不变；普通 SM100/SM110 kernel ABI 只多一个值为 `None` 的可选参数。

## Kernel 数据流

每个 N block 对应一个完整 physical page：

```text
load warp:  K TMA ---- scale 1 KiB cp.async.bulk ---- V TMA
                         | independent 3-stage pipeline
                         v
softmax WG0/WG1: wait -> K column scale -> score_mod/mask/softmax
                                      -> FP32 exp / unscaled row-sum
                                      -> row max(exp * sV) / online base
                                      -> P * (sV / v_base) -> FP8 -> TMEM
correction WG: O *= softmax_correction * old_base/new_base
final epilogue: O *= v_base / row_sum
```

K scale 在 FP8 QK UMMA 之后、score modifier 和 mask 之前逐 N 列应用。静态 Q descale
仍复用原有 softmax-scale fold。

V 路径维护每个 query row/work tile/split 的 attention-weighted 在线基准：

```text
e[j] = 256 * exp(score[j] - row_max)
w[j] = e[j] * V_scale[j] / 256
new_base = max(softmax_acc_scale * old_base, max(w))
safe_base = new_base if new_base > 0 else 1
P8[j] = fp8(256 * w[j] / safe_base)
O_correction = softmax_acc_scale * old_base / safe_base
row_sum = softmax_acc_scale * old_row_sum + sum(e)
O_final = O_acc * new_base / row_sum
```

row-sum 在覆盖 exp 前更新；全 mask 行保留 base=0，仅除法使用 safe_base=1。实现将 exp 与 value-scale conversion 拆成
两个 register-only helper，避免保存第二个完整 FP32 fragment，也避免 FP8 双重舍入。
SplitKV partial output 在写回前已经恢复 `v_base` 单位，因此 combine ABI 无变化。

旧方案 `max(old_base, max(sV))` 让低 attention / masked outlier 压低有效 P 的精度。
新 base 随 row-max 增长而衰减，且逐行排除 masked token；当前 P 转换输入不超过 256。
这解决审查的确定性反例，不构成任意 logits/scale 的误差保证，详见 RFC 5.2。

## Scale pipeline 与同步

- `sKVScale` 使用 3 stages，每 stage 是连续的 `2 * 128 * sizeof(float) = 1024 B`；
- load warp 使用 `CopyBulkG2SOp` 和 transaction barrier 发出单次 1D
  `cp.async.bulk` load；它不创建 tensor-map TMA descriptor；
- q-stage=2 时两个 4-warp softmax WG 共享同一 scale tile，consumer count 为 8 warps；
  q-stage=1 时为 4 warps；
- 三阶段 consumer state 作为 CuTeDSL SSA 显式从每个 softmax step 返回并回接，跨
  persistent work tile 连续推进；
- 每个 WG 在完成 K scale 读取、行基准更新和 P conversion 后 release；两个 WG 都 release
  后 producer 才能复用 stage；
- 每个 softmax thread 持有一整行，直接 register reduce max；移除 V-max WG barrier；
- 最终 base mailbox 为 `q_stage * 128` 个 FP32，每行独立。correction 在释放 stats
  stage 前读取对应行，防止下一 work tile 提前覆盖；
- 无效尾页 scale 选择为 0；MMA warp 在 V TMA wait 后、首次 PV 前清零 shared V
  的无效行，并执行 async-shared proxy fence + warp sync，处理 `0 * NaN payload`；
- 有效 payload 必须 finite，有效 scale 必须 finite 且 >0。reader 不新增数据值扫描；
  有效 NaN/Inf 或 FP32 中间值溢出不承诺 finite 输出。
- 2CTA 被接口和 kernel constructor 双重关闭，避免误用 CTA-local barrier。

`_setup_attributes()` 先从 224 KiB 主预算扣除 3 KiB scale storage、逐行 mailbox
及 scale barriers，再推导 KV stage。
固定 FP8 D=128 配置预计 q-stage=2 从 8 个 KV stages 降为 7，q-stage=1 从 11 降为
10；最终 shared size、寄存器和 occupancy 必须以 B200/B300 生成代码为准。

## CUDA Graph 属性

cache payload/scale view 由 caller 在 bind 阶段创建；reader 不新增 cache storage、
`.item()`/host sync 或 `.contiguous()`。现有接口仍在调用时构造 detach/uint8 view；
多 split 调用创建 out_partial/lse_partial，未预分配 out/LSE 时也会分配输出。
因此 eager/capture 不承诺零分配，PR A 没有外部 split workspace API。capture 可以
使用 PyTorch graph pool；replay 时不再执行这些 Python view/allocator 操作。

PR A 测试 B=1/2、varlen-Q decode、single/multiple/auto split：原地改变 Q/K/V、scale、
page table 和长度，毒化输出后 replay 100 次，每次与独立 eager buffer 及 FP32 reference
比较。piecewise custom-op 边界、writer dependency 和 rebind/recapture 仍由 PR B 验证。

## 测试与 benchmark

新增测试采用编译/实机两段门禁：

```bash
FLASH_ATTENTION_FAKE_TENSOR=1 \
FLASH_ATTENTION_ARCH=sm_100 \
CUTE_DSL_ARCH=sm_100 \
pytest -q tests/cute/test_flash_attn_fa4_per_token_head_kv.py

# B200/B300 上运行数值与 CUDA Graph；同时会复用/运行编译矩阵
FLASH_ATTENTION_FAKE_TENSOR=0 \
pytest -q tests/cute/test_flash_attn_fa4_per_token_head_kv.py
```

覆盖：

- q-stage=1/2、varlen Q、MHA/GQA/MQA、pack-GQA on/off、SplitKV specialization；
- feature-off static-FP8 baseline 的 SM100 ABI 与 const-folded math 路径；
- K/V/scale 共用同一 LBHNC raw allocation 的真实 stride/offset ABI；
- constant scale 在 causal、non-causal + softcap、local + learnable-sink 下与原
  per-tensor descale 路径自洽；
- token/head 可变 scale 与“已量化 payload 再反量化”的 FP32 output/LSE reference，
  确认 V scale 不进入 softmax denominator；
- non-causal persistent scheduler 跨 work tile/head 的 `v_base` mailbox 所有权；
- 低 attention / masked V outlier、具有显著旧 O 贡献的 256x base growth；
- 同输入 1/2/实际 auto 多 split 对比，非 causal page permutation；
- 非单位 Q descale、MHA/GQA/MQA、连续/strided scale 交替调用；
- 可变 scale 的 softcap、local/sink、score_mod、pack on/off；16K decode；
- 混合 varlen Q/K、全 mask 行与空 split；graph 中共享 physical prefix page；
- K length=1/127/129，分别 poison 尾部 scale、V payload、两者；
- 更新输入且毒化输出的 full CUDA Graph capture/replay；
- 不依赖 torch 的 CPU 数学回归（含删除 correction 的 mutation 敏感性检查）；
- mode、Q descale、K/V descale 和 layout 的负向门禁。

Blackwell attention-only benchmark：

```bash
python benchmarks/benchmark_fa4_per_token_head_kv.py --seqlen-k 8192
python benchmarks/benchmark_fa4_per_token_head_kv.py --seqlen-k 8192 --cuda-graph
```

两条命令均输出 graph 与 eager 指标；`--cuda-graph` 保留为兼容 flag。
默认在 graph 内用 external timing events 包围 32 次 attention，replay 后用设备事件差
除以次数，报告 batch-mean p50/p99 和对应 PTH/BF16、PTH/static-FP8 ratios。
另报包含 dispatch 和 completion wait 的 eager wall p50/p99，后者不用作 kernel gate。
每种模式记录实际 split 数；同时输出 GPU/软件版本与 cache bytes。相同 buffer 被反复
使用，这些 warm-cache 数据不能单独证明 DRAM bandwidth-bound；batch-mean p99 也不等于
单请求 p99。默认覆盖 batch 1/4/16 decode 和 batch-1、Q=512 prefill。

## Blackwell 合入门禁

在 B200 或 B300 runner 上至少执行：

1. FakeTensor 编译矩阵，确认 q-stage=1/2 和 SplitKV 无 CuTeDSL/ptxas 错误；
2. 全部新增 GPU tests，并运行现有 BF16/FP16、block-sparse、2CTA、hd256/MLA
   与 mask/score-mod 回归集合；
3. `compute-sanitizer --tool memcheck` 与 `--tool racecheck`；
4. benchmark 分开记录 graph batch-mean GPU latency 与 eager wall time；
5. Nsight Compute 确认 K/V 保持 TMA、scale 每 block 只有 1 KiB 持久读、没有额外
   V-scale prepass，并记录 shared memory、register 和 active CTA/SM。

最低性能门槛沿用 RFC：KV length >= 4K 时 PTH attention 不超过 per-tensor FP8 的
1.10x；KV length >= 16K 的 bandwidth-bound decode 必须优于 BF16，才能在 vLLM 中
默认启用。未取得硬件数据前不能承诺 prefill 或小 batch decode “零退化”。

## PR B 接口约定

PR B 必须传入同一 raw page storage 上预先绑定的 K cache、V cache 和 scale view，并
保证：

- LBHNC/HND、page/block size 128、264 B/token/head；
- scale view 满足本文件 stride/alignment contract，forward 内不 `.contiguous()`；
- Triton writer 先写 payload/scale，随后 attention 在同一 stream 读取；
- piecewise graph 保留 `unified_kv_cache_update` splitting-op 与 dummy dependency；
- full graph capture 前预热 writer 和本 PR specialization，replay 期间 cache base pointer
  稳定；
- cache rebind/sleep-wake 后同时失效 views 和旧 graph。
