# FlashMLA API 文档功能说明

## ✅ 已实现的功能

### 1. API按功能相关性排序

所有46个API都按照`order`字段进行了排序，相似功能的API紧密排列在一起：

**CUDA原生指令**（order: 1-5）
- 1. atomicAdd（原子操作）
- 2. __shfl_sync（Warp级通信）
- 3. __ldg（内存访问优化）
- 4. fence_barrier_init（同步原语）
- 5. cudaFuncSetAttribute（核函数配置）

**CUTLASS/CuTe库**（order: 10-60）
- 10-13: 基础数据结构（make_shape, make_stride, make_layout, make_tensor）
- 20-21: 内存指针（make_smem_ptr, make_gmem_ptr）
- 30-33: 数据传输（cute::copy, make_tma_copy, prefetch_tma_descriptor, SM90_TMA_LOAD）
- 40-41: 矩阵乘法（make_tiled_mma, partition_fragment_C）
- 50-51: 布局优化（coalesce, tile_to_shape）
- 60: Warp协调（canonical_warp_idx_sync）

**FlashMLA特有**（order: 100-160）
- 100-102: UMMA布局（Layout_K_SW128_Atom, Layout_K_SW64_Atom, UMMA::Major）
- 110: 数据准备（SM100_UTCCP_128dp256bit_1cta::copy）
- 120-123: UMMA矩阵乘法（utcmma_ss, utcmma_ts, SM100_MMA_F16BF16_WS_TS_NOELECT, SM100_MMA_F16BF16_WS_SS_NOELECT）
- 130-134: 同步原语（umma_arrive_noelect, arrive_and_expect_tx, complete_transaction, elect_one_sync, transac_bar_t）
- 140-142: 内存屏障（fence_view_async_tmem_load, fence_view_async_shared, tcgen05_after_thread_sync）
- 150-152: 特殊内存操作（tma_gather4, tmem_ld_32dp32bNx, TMA::CacheHintSm90::EVICT_LAST）
- 160: 数据类型转换（__float22bfloat162_rn）

**C++语言特性**（order: 200-213）
- 200-201: 类型推导和别名（decltype, using）
- 210-213: 错误检查和调试（CUTE_INVALID_CONTROL_PATH, CUTLASS_CUDA_DRIVER_WRAPPER_CALL, KU_CUDA_CHECK, TRAP_ONLY_DEVICE_ASSERT）

### 2. 子分类显示

每个API都有`subcategory`字段，在界面上显示为：

```
[分类颜色点] CUDA原生指令 • 原子操作
[分类颜色点] CUTLASS/CuTe库 • 基础数据结构
[分类颜色点] FlashMLA特有 • UMMA矩阵乘法
```

### 3. GitHub源代码链接

每个API都有`sourceLink`字段，点击"查看源码"按钮可以直接跳转到：

- **CUDA原生指令**：NVIDIA官方文档
  - 例如：`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomic-functions`

- **CUTLASS/CuTe库**：CUTLASS GitHub仓库
  - 例如：`https://github.com/NVIDIA/cutlass/blob/main/include/cute/layout.hpp`

- **FlashMLA特有**：FlashMLA GitHub仓库
  - 例如：`https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/helpers.cuh`

- **C++语言特性**：cppreference.com或相应的GitHub仓库
  - 例如：`https://en.cppreference.com/w/cpp/language/decltype`

## 🔍 如何验证

### 方法1：查看源代码
```bash
# 检查apiData.ts中的字段
grep -E "(subcategory|order|sourceLink):" client/src/data/apiData.ts | head -20

# 检查排序代码
tail -5 client/src/data/apiData.ts
```

### 方法2：运行项目
```bash
pnpm install
pnpm dev
```

然后访问 http://localhost:5173，您会看到：
1. API卡片上显示子分类（例如"原子操作"、"基础数据结构"）
2. API按order字段排序（atomicAdd是第一个，TRAP_ONLY_DEVICE_ASSERT是最后一个）
3. 点击任意API，在详情页右上角有"查看源码"按钮

### 方法3：使用Node.js验证
```bash
node -e "const fs=require('fs'); const c=fs.readFileSync('client/src/data/apiData.ts','utf8'); console.log('subcategory:', c.includes('subcategory:')); console.log('order:', c.includes('order:')); console.log('sourceLink:', c.includes('sourceLink:')); console.log('sort:', c.includes('apiData.sort'));"
```

应该输出：
```
subcategory: true
order: true
sourceLink: true
sort: true
```

## 📝 代码位置

- **API数据**：`client/src/data/apiData.ts`
  - 第8-21行：定义APIItem接口（包含subcategory、order、sourceLink字段）
  - 第30-1500行：定义所有46个API的详细数据
  - 最后一行：`apiData.sort((a, b) => a.order - b.order);`

- **界面显示**：`client/src/pages/Home.tsx`
  - 第177行：API卡片显示子分类
  - 第222行：详情页显示子分类
  - 第227-240行：详情页显示"查看源码"按钮

## 🎯 设计理念

参考PyTorch文档的组织方式，我们将相似功能的API放在一起：
- 就像PyTorch将`torch.is_tensor`和`torch.is_storage`放在一起
- 就像PyTorch将`torch.zeros`和`torch.ones`放在一起

这样用户在检索时可以快速找到相关的API，提高文档的可用性。
