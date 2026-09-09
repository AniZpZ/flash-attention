# RFC：FA4 / Blackwell 下的 per-token-head FP8 KV cache

- 设计版本：2026-09-09 复审修订版，依据 `agent_space/fa4_pth_review/RFC_REVIEW_20260909.md`
- 状态：设计修订；当前 checkout 尚未实现 PR A/PR B；FP8 P 快路径禁止默认启用
- 修改基线：`fa4_fp8_kv`（审阅时为 `7484d4751a4569fb30e5c0604581f1b02ae3df71`）
- 目标集成：vLLM FlashAttention backend
- 目标硬件：Blackwell 数据中心系列的 compute capability 10.x，FA4 `FlashAttentionForwardSm100`
- 首版固定规格：FP8 E4M3、`head_dim=head_dim_v=128`、paged KV、`page_size=block_size=128`
- 首版执行模式：eager 正确性、piecewise CUDA Graph 和 full CUDA Graph
- 非目标：FA3/Hopper、SM11x、SM120、ROCm，以及其他 head size/block size

当前源码基线为 flash-attention `7484d4751a4569fb30e5c0604581f1b02ae3df71`、
vLLM `5893426b88f7b3cd21101d194eb1c6f0a6f0e27b`。本文件中的新增接口、
kernel 和测试均为待实现要求。PR A 说明中提到的 `7ec1b10` 和上轮静态测试是历史
记录，不是当前 checkout 的交付或验证证据；本修订也不恢复该实现。
已执行复审 CPU 反例，以及修订后的 float64/Decimal 方程、空行/sink 和 byte-address
模型核验（记录在 `agent_space/fa4_pth_review/rfc_revision/`）。
这些不验证 GPU 的 FP32 舍入；CuTeDSL 编译、GPU 数值、同步、CUDA Graph 和性能
均未验收。以后每项实现必须附可检出的完整 commit 和对应测试报告。

## 1. 摘要与决策

本 RFC 建议为 FA4 增加真正的 per-token-head FP8 KV cache：每个
`(token, kv_head)` 分别计算 K scale 和 V scale，K/V payload 以 FP8 E4M3
存储，scale 以 FP32 与 KV page 一起存储。

关键决策如下：

1. 保留 FP8 KV 存储及 Blackwell 原生 FP8 UMMA 的性能目标，同时增加读取同一
  page ABI 的 FP32 reader，作为数值基线和错误预算超限时的回退。FP32 路径在
  寄存器中反量化，不创建全序列 BF16/FP32 KV cache 副本。
2. K scale 在 QK 之后、softmax 之前按 score 的 N 列施加。
3. FP32 reader 直接累积 `exp(logit-m) * sV * float(V8)`，不量化 P。
  实验性 FP8 快路径在概率转成 FP8、写入 TMEM 前按 P 的 N 列施加 V scale，
  并累计 P 舍入误差估计；超预算的 query row 在 GPU 上完整重算。
4. FP8 快路径使用逐 query row 的 attention-weighted 在线归一化基准 `v_base`，并把 `v_base` 的变化合并进 FA4 已有的
  online-softmax O correction；不使用跨请求、跨 page 的全局原子最大值，也不做
   V-scale 全序列预扫描。
5. FP8 快路径的 K/V payload 继续走当前 tensor-map TMA 通路；scale 由独立的小型 1D
  `cp.async.bulk` pipeline 异步加载。
  每个 128-token page、每个 KV head 的 scale tile 恰好为 1 KiB。
6. vLLM 侧将 scale 嵌入同一个 page allocation，首版只接受 `LBHNC/HND`
  物理布局。这样 block copy、prefix cache 和原始 page offload 不会漏掉 scale，
   同时保持 TMA 对齐。
7. K/V writer 保持为独立 Triton launch，通过 vLLM 现有
  `unified_kv_cache_update` 副作用边界和 dummy dependency 保证 write-before-attention。
   首版不尝试让 Torch Compile/Inductor 内联或融合该 writer。
8. CUDA Graph 是首版功能的一部分：writer、reader 和数值回退的 JIT 必须在 capture 前预热，
  payload/scale views 和 storage pointer 必须在 replay 期间稳定，padding slot
   必须为 `-1`。

复审已证明单分量 E4M3 P 在 256x V scale 下也会丢失重要贡献。因此本版修正了
“所有输入始终使用 FP8 PV”这一约束：正确性默认走 FP32 reader；带误差监测的
FP8 快路径仅供显式实验，完成第 5、13、14 节的验收后才可启用。它的性能必须把
检测、回退和 workspace 成本一起计入，不能用未经检查的 FP8 kernel 达成性能门槛。
这项设计变更不改变 page ABI，也不代表快路径数值问题已经在硬件上解决。

这不是把现有 FA3 原型机械移植到 FA4。FA3 原型中的全局 `v_scale_base[head]`
会形成 page ABI 之外的隐藏状态、被历史 outlier 永久污染，并妨碍 prefix sharing、
offload 和 KV connector；FA4 实现不应保留该设计。

## 2. 范围

### 2.1 首版必须支持


| 维度                       | 首版约束                                                             |
| ------------------------ | ---------------------------------------------------------------- |
| kernel                   | FP8 快路径基于 `FlashAttentionForwardSm100`；另实现同 ABI FP32 reader |
| GPU                      | compute capability major 10；包括代码当前按 SM100/SM103 family 处理的设备     |
| KV dtype                 | `torch.float8_e4m3fn`                                            |
| Q dtype                  | FP8 E4M3；由 vLLM 使用静态 Q scale 在 attention 前量化                     |
| output dtype             | BF16（沿用当前 FA4 FP8 forward）                                       |
| `head_dim`, `head_dim_v` | 128, 128                                                         |
| KV cache                 | paged cache，page table 非空                                        |
| page/block size          | 128，等于 FA4 `tile_n`                                              |
| head mapping             | MHA、MQA、GQA；重点验收 GQA，`Hq % Hkv == 0`                             |
| GQA 调度                   | `pack_gqa=True/False` 都要正确                                       |
| attention                | causal、non-causal、sliding window/local、softcap/score_mod         |
| execution                | decode、chunked prefill、varlen Q；快路径支持 SplitKV，FP32 回退按完整 row 重算 |
| graph                    | piecewise CUDA Graph；uniform decode 的 full CUDA Graph            |
| sink                     | learnable sink，完成专项数值测试后启用                                       |


### 2.2 首版明确不支持

- FA2/FA3 和 SM90/Hopper。
- `FlashAttentionForwardSm120`、SM11x、非 CUDA 平台。
- FP8 E5M2、INT8/INT4/NVFP4。
- `head_dim != 128`、`head_dim_v != 128`、`block_size != 128`。
- 非 paged KV、训练/backward。
- MLA/qv、dedicated hd256 kernel、gather KV、block sparse。
- dynamic causal（当前接口本身仍将其限制在 SM90）。
- fused FP8 output。
- 2CTA 指令路径。首版强制 1CTA；待 scale pipeline 做 cluster 级同步设计后再开放。
- vLLM cascade attention、DCP，以及会理解并重排逻辑 token-cell 内容的 KV
connector。只复制完整原始 page bytes 的通路可在 page ABI 测试通过后单独开放。
- 不以独立 `torch.compile` / `STOCK_TORCH_COMPILE` 模式为首版交付目标；
不承诺 Inductor 将 K/V quant writer 与 projection、RoPE 或 attention 融合。
- mixed prefill/decode 的 full CUDA Graph。在 FA4 metadata builder 正式宣告并通过
`AttentionCGSupport.ALWAYS` 验证前，该类 workload 必须保持 piecewise/eager fallback。

不满足门禁时，自动 backend 选择可以回退到已经支持
`fp8_per_token_head` 的 Triton backend；用户显式指定 FlashAttention 时应直接报出具体
不支持原因，禁止悄悄退化为 per-tensor scale。这个 fallback 只发生在
engine 启动和 cache allocation 之前；Triton backend 与本 RFC 的 FA4 page ABI 不同，
不允许已经写入的同一批 page 在运行时直接换 backend 解读。

### 2.3 执行模式边界

首版区分三层：

1. eager 只用于 bring-up、reference 对齐和 graph 失败时的可诊断 fallback；
2. piecewise CUDA Graph 为混合/varlen workload 的主要运行路径；
3. full CUDA Graph 首版只承诺 uniform decode，包括 batch 1 decode。

piecewise CUDA Graph 内部仍依赖 vLLM 的 FX/Inductor graph partition 机制，因此
`unified_kv_cache_update` 的 custom-op/fake-op 注册与 dummy dependency 必须保留。
本 RFC 所说的“不考虑 Torch Compile”是指不追求 standalone compile 模式、
Inductor 内联 writer 和跨算子融合，不是删除 piecewise graph 所需的最小
compile 边界。

## 3. 当前实现与缺口

### 3.1 FA4 当前能力

`flash_attn/cute/interface.py::_flash_attn_fwd` 已能在 compute capability 10.x
选择 FA4 FP8 forward，并接收 `(batch, num_kv_heads)` 的 Q/K/V descale。当前模型是
每个 sequence/head 一个常量 scale：

- `_load_effective_descales()` 把 Q 和 K 的标量 descale 相乘，然后折进 softmax
scale；
- V 标量 descale 在 correction epilogue 的最终 `1 / row_sum` 上相乘；
- `page_size == tile_n` 时 K/V 继续走 TMA；不相等时才进入 non-TMA paged path；
- `pack_gqa` 时 work-tile 的 head index 已经是 KV-head index，否则使用
`q_head // qhead_per_kvhead`。

per-token-head scale 不能复用这三个标量 descale：K scale 随 N 列变化，必须在
softmax 前改变每一个 score；V scale也随 N 列变化，必须在 PV 前改变每一列概率或
每一行 V。

### 3.2 vLLM 当前能力

vLLM 已经有：

- `KVQuantMode.FP8_PER_TOKEN_HEAD` 和字符串 `fp8_per_token_head`；
- Triton backend 的额外 scale 存储规格；
- 一个 grid 为 `(num_tokens, num_kv_heads)` 的 K/V 联合量化写入 kernel；
- 每个 `(token, head)` 两次 absmax reduction、FP8 E4M3 写入和两个 FP32 scale
写入。

但是 FlashAttention backend 当前没有声明该 cache dtype，仍把量化 cache 当作
`[K payload | V payload]`，只向 FA4 传静态 Q/K/V descale。此外，attention layer
会刻意跳过名字以 `per_token_head` 结尾的 query quantization，而 FA4 FP8 UMMA 又要求
Q/K/V dtype 一致。因此 cache layout、query quant、FlashAttention wrapper 和 FA4
kernel 必须一起修改。

现有 Triton writer 只能复用“每 `(token, head)` 计算 absmax/scale 并按 stride
写入”的生产者逻辑，不能由此推导所有 attention backend 兼容。完整兼容
还要求 allocator、page ABI、reader/dequant 数学、block copy 和 lifecycle 一致：


| backend                                 | `fp8_per_token_head` 状态 | 与本 RFC 的关系                                                              |
| --------------------------------------- | ----------------------- | ----------------------------------------------------------------------- |
| TritonAttention                         | 当前已支持                   | 量化数学/writer 可复用，但现有 inline-scale page ABI 不是本 RFC 的 FA4 scale-plane ABI |
| FlashAttention FA4                      | 当前未支持                   | 本 RFC 唯一新增的 attention consumer                                          |
| FlashInfer/Flex/B12x/HPC/TurboQuant/MLA | 不支持此 ABI                | 首版不修改、不宣告兼容                                                             |


因此 writer 应作为受 backend capability 和 cache-view helper 约束的共享实现，
不能变成“任何 backend 见到 `fp8_per_token_head` 都调用”的全局 fallback。

### 3.3 不采用现有 FA3 原型的原因

本地 `vllm_fp8_kv` / `fa_fp8_per_token_head` 原型提供了有价值的接口和 cache view
思路，但其核心 V 方案不适用于生产 FA4：

- `v_scale_base[num_kv_heads]` 位于 KV page 之外，page copy 不完整；
- 对每次写入做全局 `atomic_max`，chunked prefill 时竞争严重；
- 最大值单调不降，已淘汰 sequence 的 outlier 仍会永久降低后续 P 的 FP8 有效精度；
- prefix sharing、sleep/rebind、offload、KV transfer 都需要额外维护隐藏状态；
- 原型进入 FA3 non-TMA 路径，不能满足本 RFC 的 Blackwell TMA/UMMA 性能目标。

FA3 文件只用于理解原型，实施时不应修改 `hopper/` 或 FA3 C++ ABI。

### 3.4 现有 graph 集成状态与缺口

- Triton writer 本身没有 host sync、runtime allocation 或 atomic，完成 JIT 预热后
可被 CUDA Graph capture。
- vLLM 已通过 `unified_kv_cache_update -> dummy -> unified_attention` 表达
cache-write 副作与读后顺序。首版必须沿用该调用链，不能从 compiled
graph 中绕过 dummy dependency。
- 默认 piecewise 配置会把带 `layer_name` 字符串的
`unified_kv_cache_update` 作为 splitting op，writer 仍是独立 launch；这是首版
接受的执行模型。
- full graph model runner 会把 slot mapping padding 到 capture token count，并把无效
位置写为 `-1`。现有 writer 却以 `key.shape[0]` 决定 grid，因此接入
FA4 时必须固化这个 padding contract，并优先改为以
`slot_mapping.shape[0]` 决定 grid。
- 现有 Triton per-token-head 测试覆盖数值、随机 slot 和负 slot，但没有
覆盖 FA4 per-token-head 的 full/piecewise graph replay。
- 当前 FlashAttention metadata builder 对 FA4 实际宣告为
`AttentionCGSupport.UNIFORM_BATCH`；本 RFC 不借 writer 可 capture 之名擅自放宽为
`ALWAYS`。

## 4. 数值定义

令 FP8 E4M3 最大有限值 `QMAX = 448`。对逻辑 token `j` 和 KV head `h`：

```text
sK[j,h] = max(max_abs(K[j,h,:]) / 448, eps)
K8[j,h] = fp8(clamp(K[j,h] / sK[j,h], -448, 448))

sV[j,h] = max(max_abs(V[j,h,:]) / 448, eps)
V8[j,h] = fp8(clamp(V[j,h] / sV[j,h], -448, 448))
```

首版 `eps = 1e-6`，scale 使用 FP32。Q 使用已有的静态 scale `sQ`：

```text
Q ~= Q8 * sQ
K ~= K8 * sK[j,h]
V ~= V8 * sV[j,h]
```

对 GQA 的 query head `hq`：

```text
hkv = hq // (Hq / Hkv)
logit[i,j] = softmax_scale * sQ[hkv] * sK[j,hkv]
             * dot(Q8[i,hq], K8[j,hkv])
```

K scale 必须在 softmax/softcap 之前进入 logit。如果启用 `score_mod`，正确顺序是：

```text
FP8 QK UMMA -> multiply K column scale
             -> multiply static Q descale and softmax scale
             -> score_mod/softcap -> mask -> online softmax
```

## 5. V scale、P 精度与同 ABI 数值回退

### 5.1 必须实现的 FP32 reader

新增独立的 CuTeDSL reader，直接读取第 6 节的 FP8 payload 和 FP32 scale。每个
program 负责一个 query row/head，按 page 分块读取，使用 FP32 QK dot、exp、
V dequant 和 numerator accumulation，不经过 FP8 P，也不创建全序列反量化副本。
它是同一 FA4 serving op 的内部实现，不是切换到 vLLM TritonAttention backend。
它必须支持同样的 GQA、score_mod、mask、sink 和动态 page table 语义。

对经过 score_mod/mask 的 logits，定义：

```text
Q_ref = float(Q8) * sQ
K_ref[j] = float(K8[j]) * sK[j]
V_ref[j] = float(V8[j]) * sV[j]

# m 为 row max，l 为未乘 256 的 denominator，U 为 FP32 numerator
alpha = exp(m_old - m_new)                # 空状态用下面的安全分支
t[j] = exp(logit[j] - m_new)              # masked token 直接取 0
l_new = alpha * l_old + sum(t)
U_new = alpha * U_old + sum_j(t[j] * V_ref[j])
O = U / l
LSE = m + log(l)
```

FP32 reader 使用正常 row-max 更新，不沿用 FP8 快路径的 lazy row-max 或 max_offset。
输出在最终归一化后转 BF16，LSE 保持 FP32；不使用 TF32/BF16 dot 替代上述 FP32
运算。它用于建立同一量化输入的数值基线，仍须执行第 13 节 GPU 误差验证，
不能把实数恒等式当成 FP32 kernel 的证明。

FP32 路径不做 SplitKV，按完整 row 处理有效 KV，以提供独立于 split 划分的基线。
默认使用它，直到带监测的 FP8 快路径通过全部验收；长序列性能和寄存器开销是
必须测量的限制。原生 FP8 UMMA/TMA 的性能目标只适用于后述快路径。

### 5.2 实验性 FP8 快路径的实数不变量

FA4 FP8 softmax 使用 `max_offset=8`。以下使用自然指数，`m` 是当前 row-max
对应的自然 logit（实现仍使用 exp2 和已有 lazy row-max threshold）：

```text
alpha = exp(m_old - m_new)
e[j] = 256 * exp(logit[j] - m_new)          # 已施加 score_mod 和 mask
w[j] = (e[j] / 256) * sV[j]
b_old_rescaled = alpha * b_old
b_new = max(b_old_rescaled, max_j(w[j]))   # 每个 query row 独立
safe_b = b_new if b_new > 0 else 1
P8[j] = fp8(256 * w[j] / safe_b)
O_acc = O_acc * (b_old_rescaled / safe_b) + P8 @ V8
row_sum = alpha * row_sum_old + sum(e[j]) # 不包含 V scale
O_final = O_acc * b_final / row_sum
```

base 的语义是“到目前为止所有已处理 token 的有效 attention 权重乘 V scale 的最大值”，
以当前 `m` 为单位。忽略 P 舍入及浮点近似时，上式等于反量化 K/V 的 attention；
`row_sum` 和 LSE 与 V scale 无关。该状态只在当前 query row/work tile/split 内存在。

令 `E=sum(exp(logit-m))`，`N=sum(exp(logit-m)*sV*V8)`，则在实数中有
`row_sum=256E`、`b*O_acc=256N`，因此最终 `O=N/E`，
`LSE=m+log(row_sum/256)`。这只证明归一化和 correction 的单位正确，
不证明 P 舍入后的精度或 split 自洽性。

旧提案 `max(old_base, max(sV))` 已弃用；attention-weighted base 能避免无关
原始 sV outlier 抬高基准，但单页内部仍存在不可恢复的 E4M3 下溢。不能只修改
base，或改成每 block 独立 base，便宣告数值问题解决。

### 5.3 必须阻止的确定性反例

单页用例：B=1、Q length=1、KV length=128、D=128、non-causal。

| token | logit | sV | V8 目标坐标 |
| --- | ---: | ---: | ---: |
| 0 | 0 | 2.56 | 0 |
| 1…127 | -7 | 0.01 | 448 |

每个 token 的另一个 V8 坐标为 448，满足 absmax writer 的 scale 语义。
此时 `b=2.56`，小贡献 token 的 `P=256*exp(-7)*.01/2.56≈0.000911882`，
低于 E4M3 最近偶数舍入到零的中点 `2^-10=0.0009765625`。
127 项全部丢失：独立参考为 `0.464975957934`，无监测 FP8 P 输出为 0，
违反 `atol=rtol=0.15`。格式依据
[NVIDIA PTX 浮点类型定义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#alternate-floating-point-data-formats)。

严格 BF16 writer 可达的变体：V 原始 absmax 为 4.5 和 1152，
对应 scale 为 `4.5/448` 和 `1152/448`，比例仍为 256；
参考为 `0.467051743460`，无监测 FP8 输出仍为 0。K 原始值可取 BF16 ±7，
`sK=1/64`；K 第 0 坐标取 0 或 -7，另一个坐标固定为 7。
Q8 第 0 坐标为 16、其余坐标为零，`sQ=sqrt(128)/16`，
配默认 softmax_scale 得到相同 logits。大 V token 的目标坐标为零
不会使其 scale 非法；另一个坐标决定其 absmax。

两页用例按逻辑顺序为：

- page 0：一个 `(logit=0,sV=.01,target=0)`，127 个 `(-7,.01,448)`；
- page 1：一个 `(0,2.56,0)`，127 个 `(-20,2.56,0)`。

| CPU 数学模型 | 输出 |
| --- | ---: |
| 独立参考 | 0.245213200517 |
| 无监测 FP8，1 split，逆序遍历 | 0 |
| 无监测 FP8，2 splits | 0.246193475255 |
| 无监测 FP8，交换逻辑 page 顺序 | 0.246193475255 |

这些是 CPU 方程模型结果，不是 GPU 测试结果。复现脚本为
`agent_space/fa4_pth_review/rfc_weighted_counterexample.py`；实现时必须把构造
迁入正式测试，不能依赖会被清理的 scratch 文件。两个反例以及 BF16 可达变体
均为发布阻断测试，必须比较所有目标坐标，禁止用平均误差或放宽阈值掩盖。

### 5.4 快路径的误差预算与 GPU 回退

仅按原始 sV 比值或 `max(P)<=256` 选择 FP8 路径不足以保证精度。本版选用
逐 row/split 的 P 舍入误差监测；未实现并验证监测时只能运行 FP32 reader。

令 `u[j]=256*w[j]/safe_b`，`p[j]=float(P8[j])`，使用实际写入 TMEM 的
同一份转换结果计算 residual，不能用另一条转换近似。有效 V8 的绝对值至多 448，
故忽略其他浮点舍入时，可维护对所有输出坐标同时成立的误差界：

```text
c = alpha * b_old / safe_b
d_old = 0 initially                         # 与 O_acc 相同的归一化单位
d_new = c * d_old + 448 * sum_j(abs(p[j] - u[j]))
err_P = d_final * b_final / row_sum          # 最终输出单位，不含 BF16 cast
P_error_budget = 2^-12                      # 每 row/split 的绝对误差预算
```

该界针对 P 量化引入的 numerator 误差；不包含 Q/K 量化、exp 近似、FP32
correction/accumulation 或 BF16 输出舍入，也不能替代整体 reference 测试。
GPU 实现必须对非负误差累积、比例和最终比较提供保守舍入处理，并用独立高精度
模型验证其不会低估 P 误差。任何无法确认保守性、非有限中间值或预算超限都标记
回退；在浮点边界处理验证完成前，不允许把这个实数公式直接当作可靠的放行判定。
预算固定在编译/配置中，不能根据测试是否通过临时放宽。

执行顺序固定如下：

1. 快路径写每个 row/split 的 FP32 partial O、LSE 和独占 `needs_recompute`
   标志；标志每次调用完整覆盖，空 split 写 false，不使用 atomic。
2. 常规 LSE combine 合并 partial O；对同一 query row 的标志作 OR。任一 split
   超预算即重算整个 row，避免复用受污染 partial。所有 partial 都安全时，实数
   combine 的非负归一权重不会放大它们各自的绝对 P 误差上界。
3. 同一 stream 上固定启动 FP32 reader 回退 kernel；每个 row 先读标志，
   false 直接返回，true 从原始 page table 和同一 cache 完整重算 O/LSE，
   覆盖快路径结果。无 split 时沿用同样的后处理契约。
4. 不通过 host 读取标志，不在 replay 中分配 workspace；固定后处理 launch
   允许回退比例在 graph replay 间变化。重新计算完成前，后续算子不可读输出。

上述反例必须触发回退，最终满足第 13.3 节更紧的阈值。还须验证无需回退的精确
可表示 P、预算边界、抵消、跨 block base 改变和所有/部分 row 回退。
保守界可能使大量正常 row 回退；这是性能风险，不能通过关闭监测规避。
独立 P 格式或多分量 P 可另行提案，但本版不假定它们已解决问题。

### 5.5 O correction 与空工作契约

每次将 `alpha * old_base / safe_b` 写入既有 correction 通道。这个比值在实数中
属于 `[0,1]`，因此 correction warp 的 `scale < 1` 判定仍成立；base 本身在 row-max
增长时可以下降，不能再假设其单调不减。第一个 block 使用 O zero-init。

row_sum 必须先用未乘 V scale 的 FP32 exp 更新，再覆盖该 fragment 并转换 P8。
初始化 `m=-inf,row_sum=0,b=0,O_acc=0,d=0`；FP32 reader 初始化
`m=-inf,l=0,U=0`。若 `m_new` 仍为 -inf，exp 计算使用安全值
`m_eval=0`，masked 项直接为零；旧 denominator 为零时 `alpha=0`，
不得求值 `exp(-inf-(-inf))`。若只有当前 block 全 mask 而旧状态有效，
保留旧 m，令 alpha=1，不丢弃旧 numerator。
全 mask 状态存储实际 base=0，仅除法使用 safe_b=1。

| 情形 | 输出与调度约定 |
| --- | --- |
| 无有效 KV、无 sink 的 query row | O 全零，LSE=-inf；不执行最终除零或 log(0) |
| 只有有限 sink | O 全零，LSE=sink logit；sink 只计入 denominator |
| 空 split | partial O=0、partial LSE=-inf、回退标志=false；combine 忽略；全空时用空行分支 |
| Q length=0 / 零 query span | 不创建有效 query work tile，不读 Q/page table，不写有效输出 |
| `seqused_k=0` 且 Q 非空 | 不发出 K/V TMA、scale load 或 page-table 索引；直接输出空行/sink 结果 |
| 非空 KV，但某 query 全 mask | 可共享其他有效 row 的 tile load；该 row 的 exp、base、P 贡献均为零 |

sink 按一个 V=0 的虚拟项合并，改变 m 时同步缩放 denominator/numerator。
SplitKV 的 sink 权重只能添加一次（由 combine 统一添加；非 split 在 epilogue 添加），
不能在每个 split 中重复计入。FP32 reader 同样只添加一次。
零 KV 的绕过必须由 loader、MMA、softmax、correction 和 epilogue 使用一致条件；
现有 non-split 强制处理首 block 的逻辑必须专门修正，不能假设已有 kernel 自然覆盖。

### 5.6 mask、尾页与输入契约

- SplitKV partial O 在写出前乘回各自 base，combine 无需新增 metadata；同输入的
  1/2/auto splits 以及非 causal page permutation 必须做数值比较。
- learnable sink 仅加入 denominator，不进入 V numerator，LSE 保持原有语义。
- causal/local mask 在计算 exp 和行基准之前生效。每个 query row 的 masked outlier
  权重为零，不得用整 WG 的原始 V max 替代该行基准。
- `seqused_k` 外的 scale 不参与计算。仅将 P 置零不足以防止 `0 * NaN V8`；MMA warp
  在 V TMA 完成后、第一次 PV 前清零 shared-memory V tile 的无效行，再执行
  async-shared proxy fence 和 warp sync。只修改当前 owned stage，不写回全局 cache。
  FP32 reader 对无效 token 使用真正的 predicated load/计算，不能先读毒值再乘零。
- 有效 Q/K/V payload 应为有限值，有效 descale 应有限且严格为正；writer 对全零
  token 使用 epsilon scale。reader 不额外扫描或同步检查这些数据值。有效输入含
  NaN/Inf、非正 scale 或 FP32 中间结果溢出不承诺 finite 输出；无效尾页允许填毒。

### 5.7 替代方案取舍


| 方案                           | 拒绝原因                                             |
| ---------------------------- | ------------------------------------------------ |
| 全局单调 `v_scale_base[head]`    | 隐藏状态、原子竞争、历史 outlier 污染、page copy 不完整            |
| 每次 attention 预扫描全序列 V scale  | 多读 4 B/token/head，并把 softmax 启动推迟到扫描结束           |
| 每 page 一个原子 page-max         | prefill 时同一 page/head 最多 128 个原子竞争；还要扩展 page ABI |
| 直接把 `P * sV` 转 FP8           | scale 通常远小于 1，显著增加概率下溢                           |
| 依赖单分量 FP8 P 且不监测误差 | 已有单页 256x 反例，不允许作为默认实现 |
| 把 V8 反量化到 BF16 shared memory | 需另一套 PV layout、容量和舍入论证；本版回退选择寄存器 FP32，不假定 BF16 PV 自动解决 |
| 每 block 使用不同 base 但不校正旧 O    | 数学错误，跨 block 的 numerator 使用不同单位                  |


## 6. KV page ABI 与内存布局

### 6.1 物理布局

首版只接受 vLLM `LBHNC`（HND）布局。对一个 page 中的一个 KV head，物理字节为：

```text
head_segment :=
  payload[128][256 bytes]    # token-major within this head
    token 0: K8[128] | V8[128]
    token 1: K8[128] | V8[128]
    ...
    token127: K8[128] | V8[128]
  scale[2][128]              # FP32, kind-major
    K_scale[0..127]
    V_scale[0..127]
```

固定规格下的 offset：


| 项目             | byte offset | 大小       |
| -------------- | ----------- | -------- |
| K/V payload    | 0           | 32,768 B |
| K scales       | 32,768      | 512 B    |
| V scales       | 33,280      | 512 B    |
| 单 head segment | 0           | 33,792 B |


K/V payload 的起点、token/head/page stride，以及 scale bulk-copy 起点均须
16-byte 对齐；K/V token stride 为 256 B，单个 FP32 scale 的 token stride 是
4 B，仅要求 4-byte 对齐。scale 的 `[2,128]` 平面连续，恰好能由一次 1 KiB `cp.async.bulk` transaction 装入
shared memory。

### 6.2 视图

基于 allocator 的实际 placement 创建并缓存以下同 storage 零拷贝 view。
本版支持 compact page 和末尾 padded page，也支持共享 backing allocation 上的
非零 tensor/layer offset；LBHNC 不意味着 `block_stride == page_content_bytes`。

```text
key_cache:      [num_pages, 128, Hkv, 128], FP8
value_cache:    [num_pages, 128, Hkv, 128], FP8
kv_scale_cache: [num_pages, Hkv, 2, 128],   FP32
```

所有地址先用 byte 单位计算：

```text
head_segment_bytes = 128 * (2 * 128 + 2 * 4) = 33,792
page_content_bytes = Hkv * 33,792
block_stride_bytes = KVCacheTensor.block_stride  # allocator 的物理 stride
layer_stride_bytes = KVCacheTensor.layer_stride
layer_origin_bytes = raw.storage_offset() * raw.element_size()
                     + KVCacheTensor.offset + layer_idx * layer_stride_bytes

head_origin(page, head) = layer_origin_bytes
                         + page * block_stride_bytes + head * 33,792
K_address(page, head, token, dim) = head_origin + token * 256 + dim
V_address(page, head, token, dim) = head_origin + token * 256 + 128 + dim
sK_address(page, head, token) = head_origin + 32,768 + token * 4
sV_address(page, head, token) = head_origin + 33,280 + token * 4

K/V token stride  = 256
K/V head stride   = 33,792
scale token stride = 4
scale kind stride  = 512
scale head stride  = 33,792
K/V/scale page byte stride = block_stride_bytes
```

以上 origin 相对于 backing storage 起点；若 helper 接收的是已切到当前层的 raw
view，应从该 view 的 storage_offset/stride 得到等价地址，不得再加一次 layer offset。
创建 typed view 时，FP8 stride/offset 单位为 1 B；FP32 scale 的所有 byte
stride/offset 除以 4 后才可传给 `as_strided`。例如 scale page stride 是
`block_stride_bytes/4`，不是 `page_content_bytes/4`。

bind 阶段必须验证：layout=LBHNC；head segment 内无额外 padding；
`block_stride_bytes >= page_content_bytes`；payload/bulk 基地址与 stride 对齐；
所有 views 的最大字节地址位于本层 allocator 授权的 page 区域和 backing storage 内；
非共享的 live layer/page 区域不重叠。不得绕过 allocator 对 cache-group alias 的
所有权管理。其他 placement 明确报错，不能只验证同 storage 和对齐。

Hkv=2 时 content 为 67,584 B，若物理 block stride 为 131,072 B，page 1 必须
从 131,072 B 处开始，不能从 67,584 B 处开始。此例、多层非零 offset、raw 自带
storage_offset、页尾 padding、非法重叠、copy 与 rebind 均须纳入 view 测试。

vLLM allocator 的逻辑 state content 仍声明为：

```text
state_content_bytes = 2 * head_dim * sizeof(FP8) + 2 * sizeof(FP32)
                    = 264 bytes
```

物理 view 不把每个 token 的 8-byte scale 放在 token payload 后，而是把相同总字节数
重新解释成 head-local payload plane 和 scale plane。这一安排是保持 K/V TMA stride
和 scale bulk-copy 连续性的关键。

### 6.3 内存成本

每 token/head：

- BF16 K+V：`2 * 128 * 2 = 512 B`；
- per-tensor FP8 K+V：`256 B`；
- per-token-head FP8 K+V+scale：`256 + 8 = 264 B`。

以上是有效 cache 内容大小：相对 BF16 减少 `48.4375%`，相对 per-tensor FP8
增加 `3.125%`。实际分配还包括 page padding、layer 间距、共享 allocation
的对齐空洞和 graph/workspace，必须按 allocator 实际字节单独报告；不承诺 padded
allocation 仍有 48.4375% 的节省，也不把 3.125% 字节增量解释为延迟增量。

### 6.4 为什么首版锁定 LBHNC

vLLM 的默认偏好是 LBNHC。虽然可以把整页 raw bytes 强行重新解释为 head segments，
但理解逻辑 `[N,H,C]` cell 的 connector、layout transformer 或 head-sharding 代码可能
重排错误。LBHNC 使每个 head 的 payload 和 scale 都在一个完整 segment 内，既利于
GQA head sharding，也使 page/head 粒度的复制语义明确。

FlashAttention backend 应在 cache dtype 为 `fp8_per_token_head` 时把
`supported_kv_cache_layouts()` 收紧为 `(KVCacheLayout.LBHNC,)`。若当前 classmethod
无法依据 dtype 表达约束，应增加 dtype-aware layout capability，而不是在 forward
里静默重解释任意布局。对其他 cache dtype 保持现有布局集合，避免全局性能回归。

## 7. FA4 kernel 设计

### 7.1 新的 compile-time mode

`_flash_attn_fwd` 拟新增的 serving ABI 为（当前基线尚无这些参数）：

```python
kv_scale_cache: Optional[torch.Tensor] = None
kv_scale_mode: Optional[str] = None
kv_p_mode: Optional[str] = None
```

有 scale tensor 且 mode 为 None 时自动选择 `"per_token_head"`；不传 scale tensor
和 mode 保持原路径。其他 mode 值或显式 mode 缺少 tensor 均拒绝。不提供整数枚举 ABI。

PTH 模式下 `kv_p_mode=None` 解析为 `"fp32"`；另允许 `"fp8_guarded"`，
但必须由显式实验配置开启并完成第 5.4 节监测/回退实现。非 PTH 模式不接受
kv_p_mode。没有可发布的 `fp8_unguarded` 选项；该算法仅用于反例测试。
FP32 模式始终按完整 row 执行，`num_splits` 不参与调度，实际 split 数报告为 1；
FP8 guarded 模式才应用 1/2/auto split 选择。此区别必须在接口与 benchmark 中明示。

per-token-head mode 验证：

- `arch // 10 == 10`；
- `page_table is not None`；
- K/V/Q 是 E4M3 FP8；
- `head_dim == head_dim_v == page_size == tile_n == 128`；
- `kv_scale_cache.dtype == torch.float32`；
- shape 为 `[num_pages, num_kv_heads, 2, 128]`；
- reader 要求 token stride=1、kind stride=128，head/page stride 与起始 offset 按
  16 bytes 对齐；允许独立 scale allocation 或满足这些约束的 strided view；
- `q_descale` 存在，`k_descale` 和 `v_descale` 必须为 `None`；
- 非 MLA、非 block sparse、非 2CTA、非 fused FP8 output。

compile key 包含 scale mode、P mode 和误差预算；两种 reader 使用不同 specialization。
CuTe 转换把非 leading stride 作为运行时参数传入，
故符合当前约束的 head/page stride 不需分别加入 key；测试应交替传入 contiguous 和
raw-page strided scale。vLLM PR B 则必须遵守第 6 节固定 raw-page ABI，保证 K/V/scale
同 storage 且随 page copy 一起移动；独立 reader 不替 caller 验证这一生命周期约束。

### 7.2 CuTe tensor 形状与实现分工

第 7.3—7.6 节描述 FP8 快路径。FP32 reader 按第 5.1 节实现独立的分块、
predicated FP32 计算，不能复用 FP8 P conversion；两者共用第 6 节地址语义、
GQA/head mapping、mask/score_mod 语义和第 5.5 节空行契约。

接口把 `kv_scale_cache` 转成 CuTe tensor 后，在 `FlashAttentionForwardSm100.__call__`
内转成便于 kernel 索引的：

```text
mKVScale[token, kind, kv_head, page]
```

其中 token 是 leading/contiguous dimension。GQA 使用现有 `_kv_head_idx()`，paged
逻辑 N block 使用：

```text
physical_page = mPageTable[batch_idx, n_block]
```

由于 `page_size == n_block_size == 128`，不需要除法、跨 page gather 或
`PagedKVManager` 的 non-TMA 地址生成。

### 7.3 scale bulk-async pipeline

新增独立 `pipeline_kv_scale`，而不是把 scale load 放在 softmax 热循环里做同步
global load：

1. SharedStorage 新增 `mbar_load_KVScale` 和
  `sKVScale[scale_stage][2][128]`（FP32）。
2. `scale_stage` 初始取 3，并以 benchmark 调整；每 stage 为 1 KiB。
3. 现有 load warp 在每个 N block 发出 K TMA 后，使用同一个 physical page id 发出
  一次 `[2,128]` scale `cp.async.bulk`，再发出 V TMA。
4. q-stage=1 时 softmax0、q-stage=2 时 softmax0/softmax1 是该 scale stage 的
  consumer；所有参与组 release 后 producer 才能复用该 stage。
5. softmax 等 score 的同时等待 scale tile，保留 K/V 主 pipeline 和 page table
  访问；无效尾页在首次 PV 前增加 shared V 清零。
6. 最终 base mailbox 为 `q_stage * 128` 个 FP32，每行一个；correction 必须在
  stats stage release 前读取对应行，避免下一 work tile 提前覆盖旧值。

D=128 的当前 FP8 q-stage=2 路径，粗略 shared-memory 主项为：

```text
Q stages:  2 * 128 * 128 * 1 B = 32 KiB
O stages:  2 * 128 * 128 * 2 B = 64 KiB
KV stage:      128 * 128 * 1 B = 16 KiB/stage  # K/V alias
scale stage:   2 * 128 * 4 B   = 1 KiB/stage
base mailbox:  2 * 128 * 4 B   = 1 KiB (q-stage=2)
```

当前 KV stage 计算几乎吃满 224 KiB 预算，不能直接追加 scale buffers。应把
`_setup_attributes()` 改为从预算中先扣除 scale pipeline 和固定 bookkeeping，再重新
计算 `kv_stage`；不要硬编码“减 1”。q-stage=2、scale-stage=3 时预计 KV stage 从 8
降到 7，仍需用生成代码后的真实 shared size 和 occupancy 验证。

正确性 bring-up 阶段可以先让 softmax warp group cooperative LDG 到 stage-local
shared buffer，确认数值后再接 bulk-async pipeline；该同步加载版本只能作为调试路径，不是
最终性能路径。

### 7.4 K scale 应用点

在 `softmax_step()` 从 TMEM 取出 FP32 QK score 后：

1. 使用与 `tSrS_t2r` 同构的 identity-coordinate fragment 得到每个寄存器元素的
  local N column；
2. 对 score fragment 乘 `sKVScale[scale_stage, K, column]`；
3. 再进入已有 `apply_score_mod()`、mask、row max 和 exp2 流程。

不能在 QK UMMA 前缩放 K8，也不能在 softmax 后补 K scale。前者需要生成新的 FP8 K
tile并再次舍入，后者改变了错误的概率分布。

### 7.5 逐行 P scale 与 O correction

SM100 的每个 softmax thread 持有一整行 128 列。scale stage wait 后，按第 5 节：

1. K scale、score_mod、mask、row-max 更新；
2. FP32 exp2 并更新不含 V scale 的 row_sum；
3. 在原 fragment 中计算 `w=exp*sV/256`，寄存器 reduce max；
4. 用 `max(alpha*old_base, max(w))` 更新该行 base，计算 correction；
5. 将归一化概率转换为 FP8，从同一转换结果计算第 5.4 节 residual 和误差状态，
   发布 correction stats 并写入 TMEM；实现须测量 stats 发布推迟的代价；
6. 最终 base 写入 `sVScaleBase[stage * 128 + tidx]`，随后 stats arrive；correction
   同行读取后才释放 stats stage，最终应用 `rcp(row_sum) * base`。

无需 V max 的 WG 广播或额外 named barrier。LSE 不包含 V base。feature-off 分支
保持已有 exp2/conversion/row_sum 顺序；residual 计算的寄存器临时值、额外 workspace
和 shared bookkeeping 必须纳入预算，不能继续假定与无监测转换具有相同开销。

### 7.6 同步与 race 约束

- scale pipeline 使用每 warp 一次 elected-lane release 的约定；consumer group
  为 4*q_stage 个 arrival（q-stage=1 为 4，q-stage=2 为 8），不能混用全线程
  release 与 warp arrival count。需核对所固定 CUTLASS 版本的 PipelineTmaAsync
  group/release 语义与生成 PTX；如 helper 的语义不同，适配调用层以满足该约定。
- V tail 清零必须在对应 TMA consumer wait 后、任何 PV issue 前完成；每个 store
  lane 执行 async-shared fence，全部 lanes sync 后才允许 elect-one UMMA。
- scale stage 只能在 P conversion 已经读完 K/V scale 后 release。
- 最终 `v_base` shared store 必须发生在 softmax-stats arrive 之前。
- 2CTA 在首版关闭，避免把上述 barrier 扩展为 cluster scope。

令 S=scale_stage，t 为 CTA 从 kernel 入口起实际加载过的 N block 总数。
producer 初始 index=0、phase=1；每个 consumer 初始 index=0、phase=0。
对应 transaction 的 index=`t % S`，consumer phase=`floor(t/S)%2`，
producer acquire phase=`1 XOR floor(t/S)%2`。它与 K/V 共用同一逆序 N-block
序列，但 K/V 通常每 block 推进两次，scale 只推进一次，不能共享同一个计数。

| 事件 | producer | 每个参与的 softmax consumer |
| --- | --- | --- |
| 一个有效 N block | acquire 当前 scale stage，设置预期 1024 B，由 load warp 一次 elected issue bulk copy；advance 一次 | wait 对应 stage；读 K/V scales、完成 P/residual 计算；各 warp elected release 一次；advance 一次 |
| q-stage=2 且第二个 Q tile 全 padding | 仍只生产一份 scale | softmax1 仍执行相同 wait/release/advance，只屏蔽无效 row 算术/输出 |
| 整个 work tile 为零 KV 或无 query | 不 issue、不 advance | 所有相关 warp 一致跳过，不 wait、不 advance；由空行 epilogue 处理需输出的 row |
| persistent scheduler 切换 work tile | 保留 index/phase，继续累计 t | 保留对应状态；仅重置每个 query 的 m/l/b/O/d |
| 最终 drain | 使用推进后的 producer state 等待所有 stage 被消费再退出 | release 最后一份 scale；不能漏掉未输出的 padding row 所属 warp |

不得在 persistent work-tile 边界单方面重置 pipeline state，或用 page id 代替 t。
correction 在 stats release 前读最终 base；scale release 与 V release 是两个独立
生命周期。最后一个 V stage 必须等所有 q-stage 的 PV UMMA 完成后才 release，
不能把 issue/commit 当作完成。K/V drain 沿用对应 UMMA 完成协议并做尾块专项测试。
空 work tile 的 Q/stats/epilogue handshake 也必须等量跳过或按专用空行分支完成，
不能只修改 scale pipeline。此表是实现协议，需 fake compile、PTX 和
GPU 随机延迟/racecheck 验证后才能宣告同步正确。

## 8. 量化写入设计

首版直接复用并专门化 vLLM 现有 Triton per-token-head writer：

```text
num_writer_tokens = slot_mapping.shape[0]
grid = (num_writer_tokens, num_kv_heads)
one program = one (token, kv_head)
```

wrapper 要求 `key.shape[0] >= num_writer_tokens` 且
`value.shape[0] >= num_writer_tokens`。以 slot mapping 长度作为 writer grid 的逻辑 token
数，而不是盲信 K/V 的 capture-padding shape；full graph 中二者通常相等，
非 graph/其他调用者也因此不会越界读取较短的 slot mapping。

slot/所有权契约由 scheduler/caller 在提交 writer 前保证：

- 每个非负 slot 必须满足 `slot < num_pages * 128`；负值跳过，padding 统一用 -1。
- 同一层、同次 launch 的所有有效 slot 唯一；每个目标 token cell 在写入期间只有
  一个 writer，其他 stream/请求不能并发修改或在写入完成前读取该 cell。
- 共享 prefix 中已完成的 token cell 只读；修改前必须由上层解除共享、
  copy-on-write 或转移独占所有权，复制包含 K/V payload 和两份 scale。
- page 的释放/复用必须等待该 page 上未完成的 writer 和 reader。

重复 slot 会使不同 program 的 payload/scale 交错写入，同 stream 的
write-before-attention 不能消除单个 launch 内的冲突。正常热路径不增加去重、
atomic 或 host sync；debug/integration validation 必须在发出违规 launch 前报告
越界 slot、重复有效 slot 和非法共享写入。不能以“不崩溃”为这类输入的正确行为。
上述是调用者前置条件，不表示当前 vLLM scheduler 正常路径已存在此类错误。

每个 program：

1. 读取 `slot_mapping[token]`，负 slot 直接返回；
2. 读取 128 个 K，FP32 absmax reduction，计算 `sK`；
3. 量化并写 K8，写一个 FP32 K scale；
4. 读取 128 个 V，FP32 absmax reduction，计算 `sV`；
5. 量化并写 V8，写一个 FP32 V scale。

D=128 初始使用 `num_warps=4, num_stages=1`，并对 4/8 warps 做实测。K/V 必须在
同一个 program/kernel 中完成，禁止拆成两个 launch，也不维护任何全局/page V max
原子。

每 token/head 的理论 writer traffic：

```text
read BF16 K/V = 512 B
write FP8 K/V = 256 B
write FP32 scale = 8 B
total = 776 B + slot mapping
```

writer 直接接收前述 `as_strided` payload/scale views。scale view 可向现有 writer
暴露为 `[num_pages, page_size, num_kv_heads]`，但其物理 token stride 为 1，head
stride 为完整 head segment；不能调用 `.contiguous()` 产生第二份 scale cache。

CUDA Graph 约束：

- 在 graph capture 前预热完整 specialization：BF16 input、FP8 E4M3 output、
`D=DV=128`、`block_size=128`、物理 stride/layout 和选定的 warp 数；
- capture/replay 期间不进行 Triton JIT、tensor allocation、view 创建、
`.item()` 或 host sync；
- padding 位置的 `slot_mapping[token]` 必须为 `-1`，kernel 必须在任何
K/V/scale 地址计算和 load 前返回；
- payload、scale 和 slot-mapping tensor 的 data pointer 在同一个 graph 的 replay
周期中必须稳定；
- writer 与 FA4 attention 使用同一 stream 顺序，并保留
`unified_kv_cache_update` 的 dummy dependency。

首版不打开 RoPE+KV-cache writer fusion，也不让 Inductor 改写该 Triton launch。
后续可评估把 cache update 融入 FA4 的 `k_new/v_new` 接口，但这会改变调度和
page 写后读 hazard，不属于首版。

## 9. Query quantization

FA4 当前 FP8 UMMA 要求 Q/K/V dtype 一致，因此此模式下 Q 仍需 FP8：

- 修改 attention layer，让 FlashAttention impl 可以显式声明
`requires_fp8_query_for_per_token_head=True`，从而不再被通用
`endswith("per_token_head")` 条件排除；
- 使用 `QuantFP8(static=True, GroupShape.PER_TENSOR)`；
- 保留 checkpoint 中有效的 `q_scale` 并写入 `_q_scale`；K/V 静态 scale 设为 identity，
因为真正的 K/V scale 来自 page；
- vLLM wrapper 继续把 Q descale 扩展为 `(batch, Hkv)`；K/V descale 传 `None`。

首版只支持一个静态 Q scale。有效性同时要求 scalar、finite、>0，以及可信来源：
checkpoint loaded 或显式 calibrated。需维护来源状态
`default_uninitialized / loaded / calibrated / debug_override`，不能从数值推断来源；
校准得到的 1 完全合法，初始化默认值 1 不能冒充已加载 scale。

生产模式拒绝缺失/非法来源并提示校准；debug_override 必须显式启用并记录。
普通 checkpoint load、preprocessed weights 的提前 return、reload、无 scale
默认初始化四条路径均须维护来源与值的一致性。reload 先使旧来源失效，不能让上次
加载的状态覆盖本次缺失；PTH K/V 分支不能删除已加载的 Q scale。
动态 Q scale 和 per-KV-head Q scale 留作后续工作。

## 10. vLLM 集成修改

### 10.1 `vllm/v1/attention/backends/flash_attn.py`

- 将 `fp8_per_token_head` 加入 `supported_kv_cache_dtypes`。
- `customize_spec()` 设置 `state_content_bytes=264`。
- dtype-aware 地要求 LBHNC 和 block size 128。
- `supports_combination()` 门禁 FA4、CC 10.x、D=DV=128、非 MLA/稀疏。
- 创建一次并缓存 K/V/scale raw-storage views；cache rebind、sleep/wake 或 data pointer
改变时使 view 失效，不能在 forward 热路径反复创建 Python view。view
必须在 cache bind 或 graph warmup 前建立，不能照搬 Triton backend 首次 forward
中 `torch.tensor().set_()/as_strided()/fill_()` 的惰初始化方式。
- `do_kv_cache_update()` 调用专门化 Triton writer。
- forward 将 `kv_scale_cache`、scale mode 和初始化时选定的 P mode 传入 FA4；
  K/V descale 置空。默认 P mode=fp32，实验快路径连同回退一起调度。
- 首版关闭 cascade/DCP/2CTA，并针对 connector 能力显式报错。
- 保留 `forward_includes_kv_cache_update=False` 与
`unified_kv_cache_update -> dummy -> unified_attention_with_output` 调用链。
- 首版不宣告比当前 FA4 更宽的 full-graph 能力；uniform decode 以外使用
现有 piecewise/eager fallback。

### 10.2 `vllm/vllm_flash_attn/flash_attn_interface.py`

这是 vLLM 集成时必须修改的 wrapper。vLLM 的 CMake 明确不从 flash-attention repo
复制 `vllm_flash_attn/flash_attn_interface.py`，因此只修改 fork 中同名 wrapper 不会
改变 vLLM 的 FA4 调用。

增加 `kv_scale_cache`、`kv_scale_mode` 和 `kv_p_mode` 参数：

- FA4 分支传给 `_flash_attn_fwd`；
- FA2/FA3 收到非 NONE mode 时明确拒绝；
- 不做临时 tensor 分配、host `.item()` 或 `.contiguous()`。

### 10.3 `vllm/v1/attention/backends/fa_utils.py`

把 `fp8_per_token_head` 判定单独列出，要求：

```text
fa_version == 4
device capability family == 100
head_size == head_size_v == 128
kv_cache_block_size == 128
```

不能复用现有“任意量化 KV dtype 在 FA4/SM100 可用”的宽泛布尔值。

### 10.4 `attention.py` 与 `quantization/kv_cache.py`

- 允许此 backend/mode 做静态 FP8 query quantization；
- per-token-head K/V scale 仍由 writer 动态计算；
- 不删除有效 Q scale；
- 新增缺失/非法 Q scale 及 provenance 的生产门禁和测试，允许可信来源的值 1。

### 10.5 allocator、copy 与 connector

- `AttentionSpec.state_content_bytes` 必须包含 8-byte scales，使容量规划、block copy、
prefix cache hash 对应的 page bytes 完整。
- view helper 从 allocator placement 获取 tensor offset、layer/block stride，
  按第 6.2 节建立 typed views；不能由 Hkv 推断物理 block stride。
- raw block copy/offload 使用 allocator 的实际 page 起点与完整物理 page 范围，
  测试 scale tail 和 padding 一起移动。仅当 allocator 明确把整个 block stride
  定义为该层 page 范围时，才可直接把 block stride 当作复制长度；禁止误拷相邻层。
- 任何按逻辑 token cell 解释并重排 C=264 内容的 connector 首版禁用；启用前需要
发布明确 layout/format id，不能假设 8-byte scale 紧跟每个 token payload。
- KV sharing 只有在共享同一 raw page view、第 8 节只读/独占写契约和 lifecycle
  测试通过后启用；COW 必须完整复制 payload/scale，并在发布新 page table 前完成。

### 10.6 Piecewise/full CUDA Graph 集成

#### Piecewise CUDA Graph

- 沿用 `unified_kv_cache_update` splitting-op 边界，writer 在 attention graph
segment 外独立调用；
- 保留 fake implementation 和 dummy tensor 数据依赖，防止 functionalization/DCE
删除或重排 cache write；
- 不要求 writer 与 projection、RoPE 或 Q quant 融合；
- writer 路径不得读取 CPU 动态 metadata，所有 slot 决策从 device
`slot_mapping` 获取。

#### Full CUDA Graph

- capture 前用全 -1 slots 预热 writer，仅用于禁止 writer 写入；reader 不接收
  slot mapping，全 -1 不保证它不读 cache，更不会初始化其输入。
- reader、combine 和 FP32 回退分别做 compile-only 预编译或独立 scratch warmup。
  执行式 warmup 必须准备已初始化的安全 Q/Q scale、K/V payload/scales、
  合法 page table、query offsets、KV lengths、sink 和回退标志；覆盖两个 reader
  的 specialization 和至少一次真正回退。scratch 复用目标布局/stride，对真实
  cache 逐字节比较确认未修改，不得读取尚未初始化的有效 cache cell。
- reserved/null page 必须是 allocator 合法保留的页；若 metadata 声称其 token
  有效，就必须预先初始化有限 payload 和正 scale。对于零 KV/零 Q metadata，
  reader 按第 5.5 节不发起 page load，不能靠 page id=0 掩盖错误调度。
- graph input 按 capture token count 预分配，replay 时只原地更新内容，
不替换 tensor/storage；
- `slot_mapping[num_actual_tokens:num_captured_tokens]` 每次 replay 前均填
`-1`，不依赖上一步残留值；
- graph 内允许 slot 值指向不同 physical page，但 raw cache base pointer 必须不变；
- writer padding 与 reader padding 分别维护：每次更新 query span、seqused_k 和
  page table，覆盖全 padded batch、active/padded 混合和零 query span。
- 回退标志与 split workspace 预先建立、每次 replay 完整覆盖；固定执行
  fast/combine/recompute 顺序，不因 host 读取标志而改变 graph。P mode 改变时
  丢弃旧 graph，重新 warmup/capture。
- sleep/wake、cache rebind、KV cache 重建、payload/scale view 底层 storage 改变时，
必须丢弃相关 CUDA Graph，重建 views，重新 warmup/capture；
- 首版 full graph 仅覆盖 uniform decode。mixed prefill/decode 不得在未验证时
标记为 `AttentionCGSupport.ALWAYS`。

#### Torch Compile 非目标声明

本阶段不验收 standalone `torch.compile` 的数值/性能，不开发 K/V writer
的 Inductor decomposition 或融合 pattern。但 piecewise graph 仍需要现有 custom-op
schema、fake implementation、splitting-op 和 dummy dependency；这些属于 graph 正确性
基础设施，不能删除。

## 11. flash-attention fork 的具体改动清单


| 文件                                           | 修改                                                                               |
| -------------------------------------------- | -------------------------------------------------------------------------------- |
| `flash_attn/cute/interface.py`               | 新参数、门禁、P mode 分派、scale tensor 转换、compile key、回退/workspace 调度 |
| `flash_attn/cute/flash_fwd_sm100.py`         | scale tensor类型；shared layout；scale bulk-async pipeline；loader；K/V scale 数学；最终 base fold |
| `flash_attn/cute/softmax.py`                 | exp 保留 FP32 row-sum 值，同时只对 converted P 乘 column ratio                            |
| `flash_attn/cute/flash_fwd_sm100_pth_fp32.py`（新增，拟定名称） | 同 ABI FP32 reader、GPU flag predicate、空行/sink 处理 |
| `flash_attn/cute/flash_fwd_combine.py`        | 回退标志 OR、空 split、sink 仅计一次；输出在回退完成后可见 |
| `flash_attn/cute/named_barrier.py`           | 仅在实现所需时调整；当前基线不存在需要删除的 PTH V-max barrier |
| `flash_attn/cute/block_sparse_utils.py`      | 仅当共享签名需要时透传可选状态；PTH block sparse 仍禁用，feature-off 不变 |
| `tests/cute/test_flash_attn_fa4_per_token_head_kv.py` | 新增 FA4 per-token-head direct tests、SplitKV 和 graph cases               |
| `benchmarks/` 或上述测试 CLI                      | Blackwell decode/prefill microbenchmark 与 Nsight-friendly shape                  |


不修改：`hopper/`、FA3 C++ extension、SM90 FP8 dequant path、SM120 kernel、MLA kernel。

## 12. 分阶段实践方案

### Phase 0：锁定两仓基线

当前本地 `fa4_fp8_kv` 为 `7484d47`，而当前 vLLM main 的 CMake pin 是
`506341a143fcabd4bb79052a7605ada727d6b3f5`。开始写代码前：

1. 拉取 vLLM fork 的该 pin；
2. 把 `fa4_fp8_kv` rebase/merge 到目标 pin，或明确让 vLLM 始终通过
  `VLLM_FLASH_ATTN_SRC_DIR` 使用此分支；
3. 记录 flash-attention commit 与 vLLM commit 的兼容矩阵；
4. 禁止从标准 upstream `flash-attention` main 直接拣 FA4 文件覆盖 vLLM fork。

完成条件：FA4 现有 FP8 per-tensor 测试在目标 B200/B300 环境仍通过。

### Phase 1：page ABI、view 与 writer

1. vLLM `AttentionSpec` 增加 264-byte state content。
2. 强制 LBHNC 和 block size 128。
3. 实现 raw storage -> K/V/scale 的零拷贝 view helper，在 cache bind 阶段创建，
  不在首次 forward 惰创建。
4. 让现有 Triton writer 写入新 layout，用 `slot_mapping.shape[0]` 建立 grid，
  不引入 FA3 原型的 `v_scale_base` atomic；落实有效 slot 唯一与独占写入前提。
5. 增加 writer prewarm 入口，允许用全 `-1` slot mapping 触发 JIT 而不改写
  真实 cache。
6. 添加纯 CPU/view offset 测试和 CUDA writer reference 测试。

完成条件：随机 slot mapping、负 slot、page permutation 下，逐字节反量化与 PyTorch
reference 一致；K/V 长于 slot mapping 时不越界；payload/bulk 对齐与 scale 的 4 B
token stride 正确；padded page、多层 offset 和 COW/copy/rebind 通过。

### Phase 2：FA4 数值 bring-up

1. 接通 `_flash_attn_fwd` 的 mode 和 scale tensor。
2. 先实现第 5.1 节 FP32 reader，验证独立 reference、两个反例与所有空工作边界。
3. 实验快路径暂用 cooperative scale load，实现 K column scale、online V base、
  combined O correction、实际 P residual 和保守误差累计。
4. 实现 flags/combine/完整 row 回退；不能先把无监测快路径发布给 serving。
5. 先关闭 score_mod、sink、SplitKV，再逐项打开并测试；证明 sink 只加入一次。

完成条件：与“同一批 Q8/K8/V8 + sQ/sK/sV”的独立 reference 对齐；
反例在快路径中触发回退且最终输出正确；误差判定未通过保守性验证时全部回退。
之后执行第 13.3 节原始 BF16/模型质量门槛，不能把 kernel 误差与量化误差混淆。

### Phase 3：scale bulk-async pipeline

1. 将 `[2,128]` scale plane 接为单次 1 KiB `cp.async.bulk` load。
2. 增加独立 pipeline state 和双 softmax-WG consumer accounting。
3. 从 shared-memory 预算重新计算 KV stages。
4. 用 racecheck 验证 stage reuse；用 Nsight 确认 K/V 没进入 non-TMA path。
5. 删除或仅在 debug flag 下保留同步 cooperative-load 路径。

完成条件：所有 correctness tests 保持不变，长上下文 attention latency 达到第 14 节
目标。

### Phase 4：vLLM 端到端接入

1. 修改 vLLM source-controlled wrapper。
2. 打开 backend capability、query quant 和 cache update。
3. 保留 `unified_kv_cache_update` custom-op/fake-op/dummy dependency，不注册
  writer 的 Inductor decomposition，不开启 RoPE+writer fusion。
4. 在 graph capture 前完成 view bind、writer prewarm、两种 reader/回退的安全
  scratch warmup 或 compile-only 预编译；建立回退 workspace。
5. 先打通 piecewise graph，再打通 uniform decode full graph；batch 1 必测。
6. 加入 padding replay、slot 重定向、sleep/rebind/recapture、prefix cache、raw block copy
  测试。
7. 自动 backend 选择不支持时在 cache allocation 前回退 Triton；显式 backend
  配置给出可操作报错。

完成条件：piecewise 与 full graph 各至少连续 replay 100 次，每次修改
device slot mapping，与 eager reference 的 cache bytes、scale 和 attention output 一致；
capture/replay 热路径无 JIT、host sync 和动态 cache payload/scale view 创建；reader
在 eager/capture 阶段的通用 Torch view 与 split workspace 行为见 14.4。

### Phase 5：扩展能力

根据 profiler 决定是否开放 2CTA、DCP、cascade 和 connector。任何扩展都不能改变
首版 page ABI；若必须改变，发布新的 layout version，而不是复用同一个 mode 值。

## 13. 正确性测试矩阵

### 13.1 必测 shape


| 维度           | 用例                                                    |
| ------------ | ----------------------------------------------------- |
| GQA ratio    | `Hq/Hkv = 1, 4, 8`；至少覆盖 `32/8`、`32/4`                 |
| query length | 0、1、16、128、129；varlen 中含零 query span |
| KV length    | 0、1、127、128、129、1024、4096、16384 |
| batch        | 1、8、32；混合 query/KV lengths                            |
| split        | 1、2、auto 多 split                                      |
| mask         | causal、local、softcap；边界 tile                          |
| pages        | 顺序、随机 permutation、非连续 physical page id、共享 prefix page |
| pack GQA     | true、false                                            |
| reader       | fp32、fp8_guarded；无回退/部分回退/全部回退；q-stage=1/2 |
| empty        | 全 mask row、空 split、零 KV、全 padded batch；有/无 sink |
| storage      | compact/padded page、多层非零 offset、raw storage_offset、copy/rebind |


### 13.2 专项数值构造

- K scale 跨 token 变化 32x/256x，确保不是误用 per-head scalar。
- V scale 跨 token/head 变化 32x/256x。
- 第 5.3 节单页、两页、BF16 writer 可达反例；原始无监测算法应明确失败，
  FP32 reader 和带回退的快路径最终输出都必须通过。
- P 误差预算边界两侧、下溢中点两侧、可精确表示 P、抵消、base 增长/衰减。
  独立高精度模型核对逐步误差界；不允许“reference 恰好通过”替代保守性验证。
- 按 kernel 的逆序遍历安排 outlier，使 `v_base` 在第二或更晚 N block 增长，专门验证
`old_base/new_base` O correction。
- 低相关/被 mask 的最大 V scale，以及 row-max 增长后的 base 衰减。增长测试必须
  让旧 O 有显著贡献，删除 correction 因子后应明确失败。
- 不同 KV heads 使用完全不同 scale pattern，验证 GQA head mapping。
- 最后一个 page 只有 1/127 个有效 token，分别对 scale、V payload、两者填 NaN，
  验证输出 finite 且与清洁输入一致。
- 全零 K/V、极小幅值、接近 FP8 最大值、NaN/Inf 输入的约定行为。
- SplitKV 每个 split 的 V 最大值相差 256x，验证 partial output 在 combine 前已还原单位。
- 连续调用改变超预算 row/split 集合，验证 flags 不残留；全空 split 的 OR/combine
  不产生 NaN；有 sink 时 1/2/auto splits 的 denominator 只添加一次 sink。
- writer 越界/重复有效 slot、共享 prefix 非法写入由验证层拒绝；合法 COW 后
  新 page 的 payload/scale 一致，旧共享 page 字节不变。

### 13.3 Reference 与阈值

reference 流程：

1. 使用与 writer 完全相同的规则产生 K8/V8/sK/sV，按静态 Q scale 产生 Q8；
2. `Q_ref=float(Q8)*sQ`、`K_ref=float(K8)*sK`、`V_ref=float(V8)*sV`；
3. 用独立 FP32 attention 计算 logits、score_mod、mask、sink、O/LSE；禁用 TF32，
   小型反例另用 FP64 oracle；不能把第 5.1 节待测 reader 自身当唯一 reference；
4. 分别比较 FP32 reader 与 fp8_guarded 的最终 O/LSE，单独记录未经回退的快路径
   和回退比例；二者不共用被测的 P 归一化/舍入实现。

广泛 shape 矩阵的初始门槛沿用仓库现有 FP8 KV 测试量级：
`atol=rtol=0.15`。SplitKV 与 non-split
使用更严格的自洽阈值 `atol=rtol=0.01`，必须对同一份输入执行，auto 用例确认实际
多 split。第 5.3 节三个反例最终输出逐坐标使用 `atol=rtol=0.001`；
空行要求 O 精确为零、LSE 按第 5.5 节，不能被平均误差掩盖。
FP8 P 的绝对误差预算 `2^-12` 是转换层的额外要求，与整体 0.15 门槛不是一回事。
此外要求：

- 所有有效输出 finite；
- GQA 每组映射正确；
- LSE 与 V scale 无关，遵守同一 Q/K、score_mod/mask/sink 语义；
- 固定 seed 重复执行结果一致；
- compute-sanitizer memcheck/racecheck 无错误。

阈值只是 bring-up 的上限，不应用来掩盖系统性偏差。CI 需要同时报告 max abs、max
relative、mean abs 和 cosine similarity。

另设量化质量验收：对同一原始 BF16 Q/K/V，分别测量 Q-only 量化、KV-only
量化及 Q+KV 量化的输出误差，再测相对 BF16 serving 的模型质量。
发布前须冻结模型/checkpoint、Q-scale 来源、数据集/任务、上下文范围和允许退化
阈值，并将实测结果附在 PR B。未定义质量阈值或未达标的模型不能默认启用本模式；
不能用同一量化输入的 kernel reference 通过来替代模型质量验收。

### 13.4 CUDA Graph 正确性矩阵


| 模式        | 必测用例                                              | 验收点                                            |
| --------- | ------------------------------------------------- | ---------------------------------------------- |
| piecewise | decode `B=1/8/32`，chunked prefill，varlen Q        | writer 顺序正确；与 eager cache bytes/output 一致      |
| full      | uniform decode `B=1/8/32`，capture size 大于实际 batch | padding slot 不写 cache；replay 可改变 physical slot |
| warmup    | writer 全 -1；reader 使用已初始化 scratch 或 compile-only；显式预热回退 | 完成所有 specialization，真实 cache 逐字节不变 |
| lifecycle | sleep/wake、cache rebind、storage pointer 变更        | 旧 graph/view 失效；重建、prewarm、recapture 后正确       |
| padding   | `num_actual_tokens < num_captured_tokens`         | 每次 replay 的 tail slot 均重置为 `-1`，不读上轮残留值        |
| ordering  | 新 K/V 在同一 step 立即被 FA4 读取                         | dummy dependency 存在；无 stale K/V/scale          |
| empty     | 全 padded batch、零 query span、零 KV、空 split、all-mask row、合法 null page | 无非法 page load、无死锁；空行/sink 输出正确 |
| fallback  | replay 间切换无/部分/全部 row 回退，实际触发单页/两页反例 | flags 完整覆盖，固定 launch，最终输出正确，无 host sync |


首版 CI 不以 standalone `torch.compile` 为一个独立测试象限，但不能关闭
piecewise graph 需要的 custom-op/fake-op 注册和 graph partition。

## 14. 性能测试与验收

### 14.1 对照组

1. FA4 BF16 KV。
2. FA4 per-tensor FP8 KV。
3. 同 ABI FP32 reader（正确性基线，单独记录较高计算成本）。
4. FA4 per-token-head FP8 guarded reader，包含检测/combine/回退的完整 op。
5. vLLM Triton per-token-head FP8 backend（使用各自 allocator ABI，仅作独立对照）。

### 14.2 workload

- GPU：至少一台 SM100 和一台 SM103 family 设备。
- 典型 GQA：`Hq/Hkv=32/8`、`32/4`，D=128。
- batch：1、8、32、128。
- query length：1、16、128。
- KV length：1K、4K、16K、64K、128K。
- SplitKV：1、2、auto；pack-GQA on/off。
- execution mode：eager 作参考、piecewise CUDA Graph、uniform-decode full CUDA Graph。

### 14.3 指标

- cache writer：µs、token-head/s、有效 GB/s、register、occupancy。
- attention：kernel µs、tokens/s、DRAM/L2 bytes、L2 hit rate。
- async copy：K/V tensor-map TMA 与 scale `cp.async.bulk` transaction bytes/stall；
  确认 K/V TMA 没被关闭。
- UMMA：QK/PV tensor-core utilization。
- softmax：exp2、scale reduction 和 correction stall。
- 数值回退：row 比例、P residual/误差计算开销、固定后处理 launch、重读 KV
  字节、完整 op p50/p99；包括无回退、典型分布及反例全部回退三组。
- shared memory：真实静态/动态大小、KV/scale stage 数、active CTA/SM。
- 端到端：prefill throughput、decode inter-token latency 和 TP 下吞吐。
- graph：capture 前预热时间、capture 时 graph-pool workspace 分配量、replay p50/p99、
writer 是否被重复 launch，以及 slot-mapping tail 的 H2D/device-fill 开销。

### 14.4 首版 acceptance target

- 有效 cache 内容固定 264 B/token/head，内容相对 BF16 节省 48.4375%。
  另报 allocator 实际分配、padding/layer 空洞、flags/split workspace 与 graph pool；
  padded allocation 不适用固定节省比例。
- decode、KV length >= 4K：fp8_guarded 完整 attention op 的 p50 不慢于
  per-tensor FP8 的 1.10x，计入检测、combine 和回退；不能只计第一个 FP8 kernel。
  此项是未验证的性能目标，FP32 reader 本身不承诺达到；失败则快路径保持实验状态。
- KV length >= 16K 的 bandwidth-bound decode：端到端吞吐必须优于 BF16 KV；若未
达到，不能默认启用。
- scale 的理论持久读流量为 8 B/token/head，仅为 FP8 K/V payload 的 3.125%；
快路径不增加 V-scale 预扫描；FP32 回退会重新读取该 row 的 KV/scale，必须单独
计入流量。3.125% 不能预测 residual reduction、stats 延迟或 tail 清零的耗时。
- writer 不新增 atomic、host sync 或第二个 K/V launch；其耗时不高于现有 Triton
per-token-head writer 的 1.10x。
- cache payload/scale view 在 bind 阶段创建，reader 不新增 cache allocation、
  `.item()`/host sync 或 `.contiguous()`。现有 Torch→CuTe 转换仍构造 detach/uint8 view；
  eager/capture 的多 split 调用会分配 out_partial/lse_partial，guarded 模式还需
  row/split flags，未预分配 out/LSE 时
  也会分配输出。拟议 PR A 不提供外部 split workspace API，不承诺 eager/capture 零分配。
  capture 可使用 PyTorch graph pool；replay 不执行 Python view/allocator 逻辑。
- kernel gate 使用 graph 内事件包围多次 attention 后按调用数平均的 p50，另报 eager
  wall time；batch-mean p99 不等同于单请求 p99。记录实际 split 数、GPU/软件版本和
  cache 工作集字节、P mode 和回退比例；重复地址的 warm-cache 测量不得直接宣称
  DRAM bandwidth-bound。
- piecewise graph 与 uniform-decode full graph 连续 replay 100 次均与 eager reference
一致，无 stale cache、padding overwrite 或 graph 中的 JIT/host sync。
- full graph 必须覆盖 batch 1；如果 batch 1 replay 比对应 piecewise 路径更慢，
保留 piecewise 选择，不强制 full graph。
- 不以 standalone Torch Compile 下的融合率或性能作为首版 acceptance target。

如果 scale bulk-async 导致 KV stage 减少后的损失超过同步 LDG 版本，应基于 profiler 在
2/3/4 scale stages 与 cooperative vector load 之间选择，而不是假设 bulk async 必然更快。

## 15. 构建与验证工作流

本节是实现完成后的预定流程，不是当前 checkout 可执行的功能证明。当前缺少
PTH 接口、reader、writer 集成及目标测试文件；不得把命令列出或 pytest 零收集
解释为已验收。新增测试后，报告必须包含收集数、执行数、skip 原因及两仓完整 commit。

vLLM CMake 支持从本地 fork 建立 FA4 CuteDSL symlink。首次安装示例：

```bash
cd "/Users/peng/Documents/work/small work/vllm"
VLLM_FLASH_ATTN_SRC_DIR="/Users/peng/Documents/work/small work/flash-attention" \
  uv pip install -e . --torch-backend=auto
```

集成完成后的运行时配置示例（默认 FP32 reader；实验 guarded 配置需单独记录）：

```bash
export VLLM_KV_CACHE_LAYOUT=LBHNC
vllm serve MODEL \
  --attention-backend FLASH_ATTN \
  --kv-cache-dtype fp8_per_token_head \
  --block-size 128
```

建议验证顺序：

```bash
cd "/Users/peng/Documents/work/small work/flash-attention"
pytest -q tests/cute/test_flash_attn_fa4_per_token_head_kv.py

cd "/Users/peng/Documents/work/small work/vllm"
uv run --active pytest -q tests/v1/attention -k "flash and per_token_head"
uv run --active pytest -q tests/v1/kv_cache -k "layout or copy or offload"
uv run --active pytest -q tests/v1/cudagraph -k "flash and per_token_head"
```

GPU race/sanitizer、Nsight Compute 和端到端 benchmark 必须在真实 Blackwell 机器执行。
CuTeDSL Python 文件通过本地 symlink 开发时通常不需要为每次 kernel body 修改重编
FA2/FA3 extension，但接口/安装结构变化后应重新运行 editable install。

上述 PTH direct 与 cudagraph 测试文件/用例需在 PR A/PR B 中新增；当前仓库尚无 FA4
per-token-head 的完整 graph replay 测试，不能把空 `-k` 结果当作验收通过。

## 16. 风险与缓解


| 风险                                                   | 缓解                                                                     |
| ---------------------------------------------------- | ---------------------------------------------------------------------- |
| 单页有效权重动态范围使 FP8 P 下溢 | 固化 256x 反例；默认 FP32，同 ABI GPU 回退；监测和保守舍入未验收时不放行快路径 |
| 误差界低估、flags 残留或过多回退 | 独立高精度验证、完整覆盖 flags；测试无/部分/全部回退并报告完整 op 成本 |
| `v_base` 更新遗漏 O 的单位变换或 mailbox 提前复用                    | 构造“后续 block 才出现 V outlier”的测试；stats release 前读取最终 base                 |
| scale pipeline stage 与逆序 N traversal 错位              | page id 写入 debug trace；racecheck；每 block 唯一 scale pattern              |
| 两个 softmax WG 过早 release scale stage                 | consumer count 覆盖完整 warp groups；随机延迟压力测试                               |
| shared memory 增长降低 occupancy                         | 从总预算重新计算 KV stages；比较 2/3/4 stages                                     |
| K scale 在 softcap 后应用                                | 固定调用顺序并添加 softcap reference test                                       |
| GQA 使用 query head 索引 scale                           | 统一调用 `_kv_head_idx()`；每 KV head 使用可辨识 pattern                          |
| raw page layout 被 connector 按 cell 重排                | 首版只允许 LBHNC/raw copy；发布 format id 后再开放转换                               |
| 把 page 内容大小当物理 stride 或漏加 layer offset | 从 allocator placement 绑定；多层、padded page、非零 offset 和地址边界测试 |
| 重复/越界 slot 或共享 prefix 写入 | scheduler/caller 前置条件；验证层拒绝非法 launch；共享已完成 cell 只读、COW 含 scale |
| cache rebind 后 Python view 悬空                        | view cache 记录 storage/data pointer/offset/shape/stride，bind 时失效        |
| full graph replay 仍引用旧 cache pointer                 | rebind/sleep/wake 时同时失效 view 与 graph；重新 prewarm/capture                |
| 首次 forward 在 capture 内创建 scale view 或触发 JIT          | bind 创建 view；writer 全 -1 预热，reader/回退用安全 scratch 或 compile-only |
| 空行 NaN、零 KV 仍加载首 page、padding 导致 handshake 不等量 | 安全 row-max/除法分支；统一空工作调度；全 padded batch 与 q-stage=1/2 drain 测试 |
| K/V capture padding 大于 slot mapping 导致越界             | writer grid 以 `slot_mapping.shape[0]` 为准；断言 K/V 不更短                    |
| padding slot 残留上一步的有效值                               | 每次 replay 前显式把 tail 填为 `-1`；毒化 cache 专项测试                              |
| compiler 删除/重排隐式 cache write                         | 保留 custom-op fake impl 和 writer→attention dummy dependency；检查 FX graph |
| 错把 writer 可 capture 等同于 FA4 全 workload full-graph 支持 | 首版仅 uniform decode；mixed/varlen 留在 piecewise/eager                     |
| 无有效 Q scale 导致 Q 饱和                                  | 校验 finite/>0/scalar 和来源；允许合法校准值 1，拒绝未初始化默认值冒充 |
| compile-cache 错用无 scale kernel                       | compile key 加 mode，接口严格校验 tensor presence                              |


## 17. 可观测性与回滚

- 初始化时 log once：FA version、GPU capability、KV quant mode、page layout、block
size、物理 page stride/layer offset、pack-GQA、SplitKV、P mode、误差预算、
Q-scale provenance 和 scale pipeline stages。
- 调试级别记录编译 key，不在正常 forward 打印或做 host sync。
- graph capture 时记录 graph mode、capture token/batch size、cache storage generation 和
writer/FA4 specialization key；replay 时不打印。
- 开发/debug 模式在 replay 前校验 cache storage generation 未变；生产模式由
lifecycle 机制保证，不在热路径读 host pointer 或做同步。
- 功能在 vLLM 侧先由显式 feature flag/实验 capability 开启；FP8 guarded 路径
  完成数值、同步、模型质量和完整 op 性能验收后才可默认启用。回退比例在独立
  profiling 阶段汇总，不在正常 replay 中增加 host sync。
- 回滚只需让 FlashAttention backend 不声明此 dtype，自动选择回到 Triton；cache
dtype 不得在已有 engine 内从 per-token-head 动态切回 per-tensor，因为 page ABI 不同。
此 backend 回滚需要重启并重新分配 cache；第 5.4 节的数值回退始终读取原有
FA4 page ABI，可在同一次 op 内完成，两者不可混同。

## 18. PR 拆分建议

### PR A：flash-attention fork

- FA4 interface/mode/validation；
- scale tensor 与 bring-up load；
- K scale、online V base、P conversion 和 correction；
- 同 ABI FP32 reader、P 误差监测、flags/combine/完整 row 回退；
- scale bulk-async pipeline；
- FA4 单测、benchmark、racecheck 记录。

### PR B：vLLM

- cache spec/layout/view/writer；
- source-controlled FA4 wrapper；
- backend capability 与 query quant；
- lifecycle/copy/offload tests；
- 更新 flash-attention pin 到 PR A commit。

PR A 应可被纯 op-level tests 独立验证；PR B 不应包含 FA3 ABI 变化。两者合并前固定
一组 B200/B300 性能报告，避免只验证“数值能跑”而没有验证 TMA/UMMA 和端到端收益。

## 19. 完成定义

只有同时满足以下条件才视为完成：

1. 用户配置 `fp8_per_token_head + FLASH_ATTN + block_size=128` 在 CC 10.x 确实选择
  FA4，而不是 Triton 或 FA3。
2. cache 中每个 token/head 都有独立 K/V FP32 scale，page copy 后结果不变。
3. guarded 快路径的 QK/PV 使用 FP8 UMMA、K/V 使用 TMA；FP32 正确性 reader
  和同 ABI 回退完整可用，不创建全序列反量化 cache 副本。
4. K scale 进入 softmax 前，V scale 进入 PV 前，SplitKV/GQA 数学正确。
5. 不存在外部/global `v_scale_base`、writer atomic 或 V-scale 预扫描；
  超预算 row 在 GPU 上重算，回退重读成本完整报告。
6. 反例与误差监测、空工作、sink、sanitizer、padded/multilayer layout、
  writer 所有权和 lifecycle 测试全部通过；原始 BF16/模型质量门槛已冻结并满足。
7. piecewise graph 和 uniform-decode full graph（必含 batch 1）可连续 replay，
  slot mapping 改变、padding 和新 K/V 当步读取都与 eager reference 一致。
8. capture/replay 期间无 Triton JIT、host sync、动态 payload/scale view 创建；
  cache pointer 变化后旧 graph 不会被 replay。
9. guarded 完整 op 达到第 14 节性能门槛；未达到时保持实验开关或在 engine
  启动时选择 Triton，不默认发布；不得以无监测 FP8 结果代替验收。
10. standalone Torch Compile/Inductor 内联与融合不属于本版完成定义。

当前进度仍为设计修订，以上完成条件均须由可检出的实现与验证记录逐项关闭。
