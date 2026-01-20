export interface Parameter {
  name: string;
  type: string;
  optional?: boolean;
  default?: string;
  description: string;
}

export interface APIItem {
  name: string;
  category: 'cuda' | 'cutlass' | 'flashmla' | 'cpp';
  subcategory: string;
  description: string;
  signature?: string;
  usage?: string;
  parameters?: Parameter[];
  keywordParameters?: Parameter[];
  returns?: string;
  notes?: string[];
  examples?: Array<{ code: string; output?: string; description?: string }>;
  sourceLink?: string;
  order: number;
}

export const categories = [
  { id: 'cuda', name: 'CUDA原生指令', color: 'oklch(0.45 0.15 240)' },
  { id: 'cutlass', name: 'CUTLASS/CuTe库', color: 'oklch(0.50 0.15 160)' },
  { id: 'flashmla', name: 'FlashMLA特有', color: 'oklch(0.65 0.12 30)' },
  { id: 'cpp', name: 'C++语言特性', color: 'oklch(0.55 0.20 25)' },
];

export const apiData: APIItem[] = [
  // ==================== CUDA原生指令 ====================
  // 原子操作
  {
    name: 'atomicAdd',
    category: 'cuda',
    subcategory: '原子操作',
    order: 1,
    description: '对存储在全局或共享内存中的值执行原子加法操作，确保在多线程环境下不会发生数据竞争。该函数读取位于地址address的值，将val加到该值上，并将结果存回相同地址。整个操作是原子的，即不可分割的。',
    signature: 'int atomicAdd(int* address, int val);\nunsigned int atomicAdd(unsigned int* address, unsigned int val);\nfloat atomicAdd(float* address, float val);\nunsigned long long int atomicAdd(unsigned long long int* address, unsigned long long int val);',
    usage: 'FlashMLA中用于并行计算中累加梯度、更新共享计数器或在注意力分数计算中进行安全的聚合操作。特别是在多个线程块需要对同一内存位置进行累加时。',
    parameters: [
      { name: 'address', type: 'T*', description: '指向要修改的内存地址的指针，可以指向全局内存或共享内存' },
      { name: 'val', type: 'T', description: '要加到地址处值的增量' }
    ],
    returns: '返回address处的旧值（执行加法操作之前的值）',
    notes: [
      '原子操作比普通内存操作慢，应仅在必要时使用',
      '对于float类型，在某些架构上可能精度有限',
      'double类型的atomicAdd仅在计算能力6.0及以上的设备上支持'
    ],
    examples: [
      {
        code: '__global__ void sumKernel(float* result, float* data, int n) {\n  int idx = blockIdx.x * blockDim.x + threadIdx.x;\n  if (idx < n) {\n    atomicAdd(result, data[idx]);\n  }\n}',
        description: '使用atomicAdd对数组元素求和，所有线程安全地累加到result'
      }
    ],
    sourceLink: 'https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomic-functions'
  },
  
  // Warp级通信
  {
    name: '__shfl_sync',
    category: 'cuda',
    subcategory: 'Warp级通信',
    order: 2,
    description: 'Warp级别的内禀函数，允许一个warp内的线程在没有共享内存的情况下直接交换数据。这是一种高效的线程间通信机制，利用warp内线程的同步执行特性。',
    signature: 'T __shfl_sync(unsigned int mask, T var, int srcLane, int width=warpSize);',
    usage: 'FlashMLA利用此函数在warp级别高效地进行数据交换和归约操作，例如在计算注意力分数时快速找到最大值或进行部分和的计算，避免使用共享内存的开销。',
    parameters: [
      { name: 'mask', type: 'unsigned int', description: '指定参与同步的线程掩码，每个bit对应warp中的一个线程' },
      { name: 'var', type: 'T', description: '要交换的值，类型可以是int、unsigned int、long、unsigned long、long long、unsigned long long或float' },
      { name: 'srcLane', type: 'int', description: '源线程在warp中的索引（0-31），从该线程读取var的值' },
      { name: 'width', type: 'int', optional: true, default: 'warpSize', description: 'warp的逻辑宽度，必须是2的幂且不大于warpSize' }
    ],
    returns: '返回srcLane线程的var值',
    notes: [
      '所有参与的线程必须执行相同的__shfl_sync指令',
      'mask参数确保线程同步，避免死锁',
      '仅在warp内有效，不能跨warp通信'
    ],
    examples: [
      {
        code: '__device__ float warpReduceSum(float val) {\n  unsigned mask = 0xffffffff;\n  for (int offset = 16; offset > 0; offset /= 2) {\n    val += __shfl_down_sync(mask, val, offset);\n  }\n  return val;\n}',
        description: 'warp内归约求和，每个线程最终得到warp内所有线程值的总和'
      }
    ],
    sourceLink: 'https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-shuffle-functions'
  },
  
  // 内存访问优化
  {
    name: '__ldg',
    category: 'cuda',
    subcategory: '内存访问优化',
    order: 3,
    description: '通过只读数据缓存（read-only data cache）加载数据，对于在kernel执行期间不会被修改的数据可以提高访存性能。该函数提示硬件将数据缓存在只读缓存中而非L1缓存。',
    signature: 'T __ldg(const T* address);',
    usage: 'FlashMLA中用来加载那些在注意力计算过程中保持不变的参数或数据，例如权重矩阵、位置编码或配置参数，利用只读缓存提高带宽利用率。',
    parameters: [
      { name: 'address', type: 'const T*', description: '指向要加载的只读数据的指针' }
    ],
    returns: '从address加载的T类型值',
    notes: [
      '仅对全局内存有效',
      '数据必须在kernel执行期间保持不变',
      '在计算能力3.5及以上的设备上可用'
    ],
    examples: [
      {
        code: '__global__ void matmulKernel(const float* A, const float* B, float* C, int N) {\n  int row = blockIdx.y * blockDim.y + threadIdx.y;\n  int col = blockIdx.x * blockDim.x + threadIdx.x;\n  \n  float sum = 0.0f;\n  for (int k = 0; k < N; k++) {\n    sum += __ldg(&A[row * N + k]) * __ldg(&B[k * N + col]);\n  }\n  C[row * N + col] = sum;\n}',
        description: '矩阵乘法中使用__ldg加载只读的输入矩阵'
      }
    ],
    sourceLink: 'https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#ldg-function'
  },
  
  // 同步原语
  {
    name: 'fence_barrier_init',
    category: 'cuda',
    subcategory: '同步原语',
    order: 4,
    description: '初始化一个异步屏障对象，用于协调多个线程或线程块的执行顺序。屏障是一种同步原语，线程到达屏障后会等待，直到指定数量的线程都到达。',
    signature: 'void fence_barrier_init(unsigned int* barrier, unsigned int expected_count);',
    usage: '在FlashMLA的复杂计算流程中，用于协调不同线程块或warp之间的执行顺序，确保在进入下一阶段前所有必要的计算已经完成。特别用于多阶段流水线计算。',
    parameters: [
      { name: 'barrier', type: 'unsigned int*', description: '指向屏障对象的指针，通常在共享内存中分配' },
      { name: 'expected_count', type: 'unsigned int', description: '期望到达该屏障的线程数或事务数' }
    ],
    notes: [
      '屏障对象必须在共享内存中分配',
      'expected_count必须与实际到达屏障的线程数匹配',
      '通常与arrive_and_expect_tx配合使用'
    ],
    examples: [
      {
        code: '__shared__ unsigned int barrier;\n__shared__ float smem[256];\n\nif (threadIdx.x == 0) {\n  fence_barrier_init(&barrier, blockDim.x);\n}\n__syncthreads();\n\n// 各线程执行计算\nsmem[threadIdx.x] = compute();\n\n// 等待所有线程完成\narrive_and_wait(&barrier);',
        description: '初始化屏障并等待所有线程完成计算'
      }
    ],
    sourceLink: 'https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#barrier-functions'
  },
  
  {
    name: 'cudaFuncSetAttribute',
    category: 'cuda',
    subcategory: '核函数配置',
    order: 5,
    description: 'CUDA运行时API函数，用于设置特定CUDA核函数的属性，如最大动态共享内存大小、首选缓存配置等。这允许在运行时动态调整核函数的执行环境。',
    signature: 'cudaError_t cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr, int value);',
    usage: 'FlashMLA使用此函数为特定的CUDA核函数配置执行环境，例如增加共享内存的大小以满足复杂计算内核的需求，或调整L1缓存与共享内存的比例。',
    parameters: [
      { name: 'func', type: 'const void*', description: '指向核函数的指针' },
      { name: 'attr', type: 'cudaFuncAttribute', description: '要设置的属性，如cudaFuncAttributeMaxDynamicSharedMemorySize' },
      { name: 'value', type: 'int', description: '属性的新值' }
    ],
    returns: 'cudaSuccess表示成功，否则返回错误码',
    notes: [
      '必须在核函数启动前调用',
      '某些属性可能受硬件限制',
      '动态共享内存大小不能超过设备允许的最大值'
    ],
    examples: [
      {
        code: 'cudaFuncSetAttribute(\n  flashmla_kernel,\n  cudaFuncAttributeMaxDynamicSharedMemorySize,\n  98304  // 96KB\n);\n\nflashmla_kernel<<<grid, block, 98304>>>(args);',
        description: '设置核函数的最大动态共享内存为96KB'
      }
    ],
    sourceLink: 'https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html'
  },

  // ==================== CUTLASS/CuTe库 ====================
  // 基础数据结构构建
  {
    name: 'make_shape',
    category: 'cutlass',
    subcategory: '基础数据结构',
    order: 10,
    description: '创建一个表示张量维度的Shape对象。Shape是CuTe中的核心类型，可以是简单的整数元组，也可以是层次化的结构，用于描述多维数据的逻辑组织。',
    signature: 'template <class... Ts>\nShape<Ts...> make_shape(Ts const&... t);',
    usage: 'FlashMLA中用于定义Q、K、V矩阵的形状，支持复杂的tiling模式。例如make_shape(128, 64)表示128行64列的矩阵。',
    parameters: [
      { name: 't', type: 'Ts const&...', description: '可变数量的整数参数，表示各个维度的大小。可以是编译时常量（如Int<128>{}）或运行时变量' }
    ],
    returns: '返回Shape<Ts...>对象，封装了张量的形状信息',
    notes: [
      'Shape可以嵌套，例如make_shape(make_shape(8,16), 64)表示分块的形状',
      '支持编译时常量和运行时变量',
      'Shape是值类型，可以在编译时完全优化'
    ],
    examples: [
      {
        code: 'auto shape_2d = make_shape(128, 64);  // 128x64矩阵\nauto shape_3d = make_shape(32, 32, 16);  // 3D张量\nauto tiled_shape = make_shape(\n  make_shape(8, 8),  // 每个tile是8x8\n  make_shape(16, 8)  // 16x8个tiles\n);',
        description: '创建不同类型的Shape对象'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/layout.hpp'
  },
  
  {
    name: 'make_stride',
    category: 'cutlass',
    subcategory: '基础数据结构',
    order: 11,
    description: '创建一个表示张量步长的Stride对象，定义在每个维度上移动一个元素所需跨越的内存距离。Stride与Shape配合使用，完整描述数据在内存中的布局。',
    signature: 'template <class... Ts>\nStride<Ts...> make_stride(Ts const&... t);',
    usage: '与make_shape配合使用，定义数据在内存中的实际布局。例如行主序矩阵的stride为make_stride(N, 1)，列主序为make_stride(1, M)。',
    parameters: [
      { name: 't', type: 'Ts const&...', description: '可变数量的整数参数，表示各个维度的步长。步长为1表示该维度是连续的' }
    ],
    returns: '返回Stride<Ts...>对象',
    notes: [
      'Stride必须与Shape的维度数量匹配',
      '步长为1表示该维度是连续的',
      '可以使用特殊值如_0{}表示广播维度'
    ],
    examples: [
      {
        code: 'auto row_major = make_stride(64, 1);  // 行主序，列维度连续\nauto col_major = make_stride(1, 128);  // 列主序，行维度连续\nauto strided = make_stride(128, 2);  // 每隔一个元素',
        description: '创建不同内存布局的Stride'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/layout.hpp'
  },
  
  {
    name: 'make_layout',
    category: 'cutlass',
    subcategory: '基础数据结构',
    order: 12,
    description: '将Shape和Stride组合成一个Layout对象。Layout是CuTe的核心抽象，表示从逻辑坐标到内存索引的映射函数，完整描述了数据的组织方式。',
    signature: 'template <class Shape, class Stride>\nauto make_layout(Shape shape, Stride stride);',
    usage: 'CuTe的核心抽象，FlashMLA通过Layout描述和操作复杂的数据组织方式，包括tiling、swizzling等高级内存访问模式。',
    parameters: [
      { name: 'shape', type: 'Shape', description: '张量的逻辑形状，由make_shape创建' },
      { name: 'stride', type: 'Stride', description: '张量的内存步长，由make_stride创建' }
    ],
    returns: '返回Layout对象，封装了坐标到索引的映射。Layout是函数对象，可以用坐标调用得到线性索引',
    notes: [
      'Layout是函数对象，可以用坐标调用得到线性索引',
      'Shape和Stride的维度必须匹配',
      'Layout支持复杂的变换操作如slice、tile、compose'
    ],
    examples: [
      {
        code: 'auto shape = make_shape(128, 64);\nauto stride = make_stride(64, 1);  // 行主序\nauto layout = make_layout(shape, stride);\n\n// 使用layout计算索引\nint idx = layout(10, 5);  // 第10行第5列的线性索引',
        description: '创建并使用Layout对象'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/layout.hpp'
  },
  
  {
    name: 'make_tensor',
    category: 'cutlass',
    subcategory: '基础数据结构',
    order: 13,
    description: '将指向数据的指针和Layout对象组合成Tensor对象。Tensor是CuTe中的高级抽象，封装了数据的位置和组织方式，提供了类型安全的多维数组访问接口。',
    signature: 'template <class Iterator, class... Args>\nauto make_tensor(Iterator const& iter, Args const&... args);',
    usage: 'FlashMLA中创建Q、K、V张量对象，使得后续算法可以通过逻辑坐标访问数据，而不需要手动计算线性索引。',
    parameters: [
      { name: 'iter', type: 'Iterator const&', description: '指向数据的指针，可以是普通指针、共享内存指针（make_smem_ptr）或全局内存指针（make_gmem_ptr）' },
      { name: 'args', type: 'Args const&...', description: 'Layout对象或Shape/Stride参数，描述数据的组织方式' }
    ],
    returns: '返回Tensor对象，支持多维索引访问',
    notes: [
      'Tensor是视图类型，不拥有数据',
      '支持operator()进行多维索引',
      '可以通过slice、partition等操作创建子张量'
    ],
    examples: [
      {
        code: '__shared__ float smem[128 * 64];\nauto layout = make_layout(make_shape(128, 64), make_stride(64, 1));\nauto tensor = make_tensor(make_smem_ptr(smem), layout);\n\n// 访问元素\ntensor(10, 5) = 3.14f;  // 设置第10行第5列\nfloat val = tensor(20, 10);  // 读取第20行第10列',
        description: '创建共享内存张量并访问元素'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/tensor_impl.hpp'
  },
  
  // 内存指针类型
  {
    name: 'make_smem_ptr',
    category: 'cutlass',
    subcategory: '内存指针',
    order: 20,
    description: '创建指向共享内存的类型安全指针。该指针编码了所指向的内存空间信息（共享内存），使得CuTe可以根据指针类型选择正确的访问指令。',
    signature: 'template <class T>\nauto make_smem_ptr(T* ptr);',
    usage: 'FlashMLA中创建指向共享内存中数据tile的指针，与Layout组合成Tensor，用于高效的共享内存访问。',
    parameters: [
      { name: 'ptr', type: 'T*', description: '指向共享内存的原始指针' }
    ],
    returns: '返回类型安全的共享内存指针，编码了内存空间信息',
    examples: [
      {
        code: '__shared__ float smem[1024];\nauto smem_ptr = make_smem_ptr(smem);\nauto tensor = make_tensor(smem_ptr, layout);',
        description: '创建共享内存张量'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/pointer_flagged.hpp'
  },
  
  {
    name: 'make_gmem_ptr',
    category: 'cutlass',
    subcategory: '内存指针',
    order: 21,
    description: '创建指向全局内存的类型安全指针。与make_smem_ptr类似，但标记指针指向全局内存空间。',
    signature: 'template <class T>\nauto make_gmem_ptr(T* ptr);',
    usage: '创建指向全局内存中Q、K、V数据的指针，用于构建全局内存张量。',
    parameters: [
      { name: 'ptr', type: 'T*', description: '指向全局内存的原始指针' }
    ],
    returns: '返回类型安全的全局内存指针',
    examples: [
      {
        code: 'float* gmem = ...;\nauto gmem_ptr = make_gmem_ptr(gmem);\nauto tensor = make_tensor(gmem_ptr, layout);',
        description: '创建全局内存张量'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/pointer.hpp'
  },
  
  // 数据传输操作
  {
    name: 'cute::copy',
    category: 'cutlass',
    subcategory: '数据传输',
    order: 30,
    description: 'CuTe库中的通用数据复制算法，根据输入和输出张量的布局自动生成高效的复制操作。支持多种内存层级之间的数据传输，并自动优化访问模式。',
    signature: 'template <class Tensor>\nvoid copy(Tensor const& src, Tensor& dst);',
    usage: 'FlashMLA中用于在不同内存层级（全局内存、共享内存、寄存器）之间搬运数据块，自动处理布局转换和访问优化。',
    parameters: [
      { name: 'src', type: 'Tensor const&', description: '源张量，可以位于任何内存层级' },
      { name: 'dst', type: 'Tensor&', description: '目标张量，可以位于任何内存层级' }
    ],
    notes: [
      'src和dst的shape必须兼容',
      '自动选择最优的复制策略（向量化、合并访问等）',
      '支持异步复制（如TMA）'
    ],
    examples: [
      {
        code: '__shared__ float smem[1024];\nfloat* gmem = ...;\n\nauto gmem_tensor = make_tensor(make_gmem_ptr(gmem), \n                               make_layout(make_shape(32, 32), make_stride(32, 1)));\nauto smem_tensor = make_tensor(make_smem_ptr(smem),\n                               make_layout(make_shape(32, 32), make_stride(32, 1)));\n\ncute::copy(gmem_tensor, smem_tensor);  // 全局内存 -> 共享内存',
        description: '从全局内存复制数据到共享内存'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/algorithm/copy.hpp'
  },
  
  {
    name: 'cute::make_tma_copy',
    category: 'cutlass',
    subcategory: '数据传输',
    order: 31,
    description: '创建TMA（Tensor Memory Accelerator）复制操作。TMA是Hopper架构引入的硬件加速器，可以在后台异步地将数据从全局内存传输到共享内存，与计算并行执行。',
    signature: 'template <class CopyOp, class GTensor, class SLayout>\nauto make_tma_copy(CopyOp, GTensor const& gtensor, SLayout const& slayout);',
    usage: 'FlashMLA利用TMA实现Q、K、V数据从全局内存到共享内存的高效异步加载，隐藏内存延迟，提高整体吞吐量。',
    parameters: [
      { name: 'CopyOp', type: 'template parameter', description: 'TMA操作类型，如SM90_TMA_LOAD{}或SM90_TMA_STORE{}' },
      { name: 'gtensor', type: 'GTensor const&', description: '全局内存张量，描述源数据的形状和布局' },
      { name: 'slayout', type: 'SLayout const&', description: '共享内存布局，描述目标数据的组织方式' }
    ],
    returns: '返回TMA复制对象，可用于发起异步传输',
    notes: [
      '仅在SM90（Hopper）及以上架构可用',
      'TMA传输是异步的，需要使用屏障同步',
      '可以显著提高内存带宽利用率'
    ],
    examples: [
      {
        code: 'auto tma_load = cute::make_tma_copy(\n  SM90_TMA_LOAD{},\n  gmem_tensor,\n  smem_layout\n);\n\n// 发起异步加载\ntma_load(smem_tensor, gmem_tensor, barrier);',
        description: '创建并使用TMA加载操作'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/copy_traits_sm90_tma.hpp'
  },
  
  {
    name: 'cute::prefetch_tma_descriptor',
    category: 'cutlass',
    subcategory: '数据传输',
    order: 32,
    description: '预取TMA描述符到硬件的描述符缓存中。TMA描述符包含了传输的所有信息（源地址、目标地址、形状、步长等），预取可以减少传输启动的延迟。',
    signature: 'template <class TMADesc>\nvoid prefetch_tma_descriptor(TMADesc const& tma_desc);',
    usage: '在发起TMA传输前调用，提示硬件提前准备，减少首次传输的启动开销。',
    parameters: [
      { name: 'tma_desc', type: 'TMADesc const&', description: 'TMA描述符对象' }
    ],
    notes: [
      '这是一个性能优化提示',
      '不影响正确性，但可以提高性能',
      '通常在kernel开始时调用一次'
    ],
    examples: [
      {
        code: 'if (threadIdx.x == 0) {\n  cute::prefetch_tma_descriptor(tma_desc_q);\n  cute::prefetch_tma_descriptor(tma_desc_k);\n}\n__syncthreads();',
        description: '预取TMA描述符'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/copy_traits_sm90_tma.hpp'
  },
  
  {
    name: 'SM90_TMA_LOAD',
    category: 'cutlass',
    subcategory: '数据传输',
    order: 33,
    description: '在SM90架构（Hopper）上实际发起TMA加载操作的底层函数。这是一个硬件指令的封装，触发DMA引擎从全局内存异步加载数据到共享内存。',
    usage: '与make_tma_copy配合，启动异步数据传输。传输可以与计算并行执行，通过屏障机制等待完成。',
    notes: [
      '这是底层操作，通常通过make_tma_copy间接使用',
      '需要正确的TMA描述符',
      '传输完成通过屏障信号通知'
    ],
    examples: [
      {
        code: 'SM90_TMA_LOAD::copy(\n  tma_desc,\n  smem_ptr,\n  gmem_coords,\n  barrier\n);',
        description: '发起TMA加载操作'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/arch/copy_sm90_tma.hpp'
  },
  
  // 矩阵乘法配置
  {
    name: 'make_tiled_mma',
    category: 'cutlass',
    subcategory: '矩阵乘法',
    order: 40,
    description: '创建CuTe的TiledMMA对象，描述如何使用Tensor Core执行分块的矩阵乘法。TiledMMA封装了MMA指令的细节，包括操作数和累加器的布局、线程到数据的映射等。',
    signature: 'template <class MMA_Atom, class... Args>\nauto make_tiled_mma(MMA_Atom const& mma_atom, Args const&... args);',
    usage: '封装MMA指令的细节，包括操作数和累加器的布局。FlashMLA使用TiledMMA来组织注意力计算中的矩阵乘法。',
    parameters: [
      { name: 'mma_atom', type: 'MMA_Atom const&', description: 'MMA原子操作，如SM80_16x8x16_F16F16F16F16_TN{}' },
      { name: 'args', type: 'Args const&...', description: '额外的配置参数，如warp tile布局' }
    ],
    returns: '返回TiledMMA对象，封装了warp级MMA操作的所有信息',
    notes: [
      'TiledMMA是编译时对象',
      '定义了warp级的MMA操作',
      '包含了线程到矩阵元素的映射关系'
    ],
    examples: [
      {
        code: 'using MMA_Atom = SM80_16x8x16_F16F16F16F16_TN;\nauto tiled_mma = make_tiled_mma(\n  MMA_Atom{},\n  make_layout(make_shape(_2{}, _2{}))  // 2x2 warp tile\n);',
        description: '创建TiledMMA对象'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_atom.hpp'
  },
  
  {
    name: 'partition_fragment_C',
    category: 'cutlass',
    subcategory: '矩阵乘法',
    order: 41,
    description: '在warp内的线程之间分配C矩阵（GEMM输出矩阵）的片段。该函数描述了Tensor Core执行后，结果如何在warp各线程的寄存器中分布。',
    signature: 'template <class TiledMMA, class Shape>\nauto partition_fragment_C(TiledMMA const& tiled_mma, Shape const& shape);',
    usage: '描述Tensor Core执行后结果在warp各线程寄存器中的分布，用于后续的累加或写回操作。',
    parameters: [
      { name: 'tiled_mma', type: 'TiledMMA const&', description: 'TiledMMA对象，描述MMA操作的配置' },
      { name: 'shape', type: 'Shape const&', description: 'C矩阵的形状' }
    ],
    returns: '返回表示每个线程持有的C矩阵片段的Tensor对象',
    notes: [
      '与Tensor Core的输出布局相关',
      '不同的MMA指令有不同的输出分布',
      '用于构建累加器张量'
    ],
    examples: [
      {
        code: 'auto tiled_mma = make_tiled_mma(...);\nauto fragment_C = partition_fragment_C(tiled_mma, make_shape(M, N));\n\n// fragment_C描述了每个线程持有的C矩阵片段',
        description: '分配输出矩阵片段'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_atom.hpp'
  },
  
  // 布局优化
  {
    name: 'coalesce',
    category: 'cutlass',
    subcategory: '布局优化',
    order: 50,
    description: '重排数据以确保合并内存访问（coalesced memory access）。合并访问是指同一warp内的线程访问连续的内存地址，可以合并为一次内存事务，大幅提高内存带宽利用率。',
    signature: 'template <class Engine, class Layout, class Profile>\nauto coalesce(Tensor<Engine,Layout> const& tensor, Profile const& profile = {});',
    usage: '优化复杂数据布局的访问模式，确保warp内线程的访问是连续的，减少内存事务数量。',
    parameters: [
      { name: 'tensor', type: 'Tensor<Engine,Layout> const&', description: '要优化的张量' },
      { name: 'profile', type: 'Profile const&', optional: true, default: 'Int<1>{}', description: '合并配置文件' }
    ],
    returns: '返回具有合并访问布局的新张量',
    notes: [
      '对全局内存访问性能影响显著',
      '可能需要额外的数据重排开销',
      '通常在共享内存中进行重排'
    ],
    examples: [
      {
        code: 'auto coalesced_layout = coalesce(original_layout);\nauto coalesced_tensor = make_tensor(ptr, coalesced_layout);',
        description: '创建合并访问的布局'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/tensor_impl.hpp'
  },
  
  {
    name: 'tile_to_shape',
    category: 'cutlass',
    subcategory: '布局优化',
    order: 51,
    description: '将tile（矩阵的子块）转换为CuTe的Shape对象。这是一个实用函数，用于在tile大小和Shape表示之间转换。',
    signature: 'template <class Tile, class Shape>\nauto tile_to_shape(Tile const& tile, Shape const& shape);',
    usage: '动态确定tile大小或在不同布局表示之间转换时使用。',
    parameters: [
      { name: 'tile', type: 'Tile const&', description: 'Tile对象或tile布局' },
      { name: 'shape', type: 'Shape const&', description: '目标形状' }
    ],
    returns: '返回对应的Shape对象',
    examples: [
      {
        code: 'auto tile_shape = tile_to_shape(TileShape{}, target_shape);\nauto tiled_layout = make_layout(tile_shape, stride);',
        description: '从tile类型创建Shape'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/layout.hpp'
  },
  
  // Warp协调
  {
    name: 'cutlass::canonical_warp_idx_sync',
    category: 'cutlass',
    subcategory: 'Warp协调',
    order: 60,
    description: '同步获取一个warp在其线程块中的规范化索引。该函数确保所有线程都已同步，并返回当前warp的唯一标识符，用于确定每个warp负责处理的数据部分。',
    signature: 'CUTE_DEVICE int canonical_warp_idx_sync();',
    usage: '协调一个线程块内的多个warp，确保它们各自处理GEMM计算的不同部分，避免重复计算和数据竞争。',
    returns: '返回warp在线程块中的索引（0到warps_per_block-1）',
    notes: [
      '包含隐式的warp级同步',
      '所有warp内的线程返回相同的值',
      '用于warp级任务分配'
    ],
    examples: [
      {
        code: 'int warp_idx = cutlass::canonical_warp_idx_sync();\nint warp_count = blockDim.x / 32;\n\n// 根据warp索引分配任务\nif (warp_idx == 0) {\n  // warp 0处理第一部分\n} else if (warp_idx == 1) {\n  // warp 1处理第二部分\n}',
        description: '使用warp索引进行任务分配'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/arch/arch.h'
  },

  // ==================== FlashMLA特有 ====================
  // UMMA布局配置
  {
    name: 'UMMA::Layout_K_SW128_Atom',
    category: 'flashmla',
    subcategory: 'UMMA布局',
    order: 100,
    description: '专门为K（键）矩阵设计的CuTe布局，使用128位swizzling模式优化内存访问。Swizzling是一种内存地址重排技术，用于减少bank冲突，提高共享内存带宽。',
    usage: '优化K矩阵的内存访问模式，减少共享内存bank冲突，提高Q×K^T矩阵乘法的性能。',
    notes: [
      'Swizzling模式与硬件架构相关',
      '128位swizzling适用于较大的tile',
      '需要与对应的MMA指令配合使用'
    ],
    examples: [
      {
        code: 'using LayoutK = UMMA::Layout_K_SW128_Atom<BF16>;\nauto smem_layout_k = tile_to_shape(\n  LayoutK{},\n  make_shape(TileM{}, TileK{})\n);',
        description: '为K矩阵创建swizzled布局'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/layout.cuh'
  },
  
  {
    name: 'UMMA::Layout_K_SW64_Atom',
    category: 'flashmla',
    subcategory: 'UMMA布局',
    order: 101,
    description: '专门为K矩阵设计的CuTe布局，使用64位swizzling模式。相比128位模式，64位swizzling适用于较小的tile或不同的访问模式。',
    usage: '适用于不同矩阵大小的访问模式优化，在tile较小时可能比SW128更优。',
    notes: [
      '64位swizzling适用于较小的tile',
      '根据tile大小选择合适的swizzling模式',
      '可以减少共享内存浪费'
    ],
    examples: [
      {
        code: 'using LayoutK = UMMA::Layout_K_SW64_Atom<FP16>;\nauto smem_layout_k = tile_to_shape(\n  LayoutK{},\n  make_shape(TileM{}, TileK{})\n);',
        description: '为较小tile创建64位swizzled布局'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/layout.cuh'
  },
  
  {
    name: 'UMMA::Major',
    category: 'flashmla',
    subcategory: 'UMMA布局',
    order: 102,
    description: 'UMMA操作的主序（major order）配置枚举，指定矩阵在内存中的存储顺序。支持行主序（Row-major）和列主序（Column-major）。',
    usage: '指定矩阵在内存中的存储顺序，影响内存访问模式和性能。FlashMLA根据计算需求选择合适的主序。',
    notes: [
      'Row-major: 行连续存储',
      'Column-major: 列连续存储',
      '主序影响内存访问效率'
    ],
    examples: [
      {
        code: 'using LayoutA = UMMA::LayoutA<UMMA::Major::Row>;\nusing LayoutB = UMMA::LayoutB<UMMA::Major::Column>;',
        description: '指定矩阵主序'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/umma.cuh'
  },
  
  // 数据准备（UTCCP）
  {
    name: 'SM100_UTCCP_128dp256bit_1cta::copy',
    category: 'flashmla',
    subcategory: '数据准备',
    order: 110,
    description: '针对SM100架构（Blackwell）的专用复制操作，将数据从共享内存移动到TMEM（Tensor Core Memory），为UMMA操作准备数据。这是Blackwell架构特有的数据准备指令。',
    signature: 'static CUTE_DEVICE void copy(uint64_t desc, uint32_t tmem_addr);',
    usage: 'Blackwell架构上的数据准备操作，将数据转换为UMMA所需的特定格式，提高后续计算效率。在FlashMLA中用于将Q矩阵从共享内存复制到TMEM。',
    parameters: [
      { name: 'desc', type: 'uint64_t', description: 'UTCCP描述符，描述源数据在共享内存中的位置和布局' },
      { name: 'tmem_addr', type: 'uint32_t', description: '目标TMEM地址，指定数据在Tensor Core内部存储中的位置' }
    ],
    notes: [
      '仅在SM100（Blackwell）架构可用',
      '128dp256bit表示数据路径宽度：128个数据点，每个256位',
      '1cta表示单个CTA（线程块）操作'
    ],
    examples: [
      {
        code: 'SM100_UTCCP_128dp256bit_1cta::copy(\n  sQ_desc + (tile_idx*128) / 16,  // 描述符偏移\n  tmem_cols::Q + tile_idx*16      // TMEM地址\n);',
        description: 'Blackwell架构的数据准备'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/utccp.cuh'
  },
  
  // UMMA矩阵乘法
  {
    name: 'ku::utcmma_ss',
    category: 'flashmla',
    subcategory: 'UMMA矩阵乘法',
    order: 120,
    description: 'Shared memory到Shared memory的矩阵乘法操作。这是FlashMLA对UMMA操作的封装，两个操作数都来自共享内存，适用于S×V计算（注意力分数乘以V矩阵）。',
    signature: 'template<typename TiledMMA, typename TensorA, typename TensorB, typename TensorFragC>\nCUTE_DEVICE void utcmma_ss(TiledMMA &tiled_mma, TensorA sA, TensorB sB, TensorFragC tC_frag, bool clear_accum);',
    usage: '针对特定数据流模式优化的MMA操作，当Q和K都在共享内存中时使用。FlashMLA在注意力计算的S×V阶段使用此函数。',
    parameters: [
      { name: 'tiled_mma', type: 'TiledMMA&', description: 'TiledMMA对象的引用，描述MMA操作的配置' },
      { name: 'sA', type: 'TensorA', description: '共享内存中的A矩阵张量（注意力分数S）' },
      { name: 'sB', type: 'TensorB', description: '共享内存中的B矩阵张量（V矩阵）' },
      { name: 'tC_frag', type: 'TensorFragC', description: 'C矩阵的寄存器片段（输出O）' },
      { name: 'clear_accum', type: 'bool', description: '是否清零累加器。true表示C=A×B，false表示C+=A×B' }
    ],
    notes: [
      '两个操作数都必须在共享内存中',
      '内部会对K维度进行循环累加',
      '根据clear_accum设置tiled_mma.accumulate_'
    ],
    examples: [
      {
        code: 'Tensor sS = make_tensor(make_smem_ptr(smem_s), layout_s);\nTensor sV = make_tensor(make_smem_ptr(smem_v), layout_v);\nTensor tO = partition_fragment_C(tiled_mma_O, shape_o);\n\nku::utcmma_ss(tiled_mma_O, sS, sV, tO, true);  // O = S × V',
        description: '执行共享内存到共享内存的MMA'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/helpers.cuh'
  },
  
  {
    name: 'ku::utcmma_ts',
    category: 'flashmla',
    subcategory: 'UMMA矩阵乘法',
    order: 121,
    description: 'Tensor core memory到Shared memory的矩阵乘法操作。这是FlashMLA对UMMA操作的封装，A操作数来自Tensor Core内部存储（TMEM），B操作数来自共享内存，适用于Q×K^T计算。',
    signature: 'template<typename TiledMMA, typename TensorA, typename TensorB, typename TensorFragC>\nCUTE_DEVICE void utcmma_ts(TiledMMA &tiled_mma, TensorA tA_frag, TensorB sB, TensorFragC tC_frag, bool clear_accum);',
    usage: '针对不同数据流模式的MMA变体，优化特定的访问模式。FlashMLA在Q×K^T计算中使用此函数，Q存储在TMEM中。',
    parameters: [
      { name: 'tiled_mma', type: 'TiledMMA&', description: 'TiledMMA对象的引用' },
      { name: 'tA_frag', type: 'TensorA', description: 'TMEM中的A矩阵片段（Q矩阵）' },
      { name: 'sB', type: 'TensorB', description: '共享内存中的B矩阵张量（K矩阵）' },
      { name: 'tC_frag', type: 'TensorFragC', description: 'C矩阵的寄存器片段（注意力分数P）' },
      { name: 'clear_accum', type: 'bool', description: '是否清零累加器' }
    ],
    notes: [
      'A操作数在TMEM，B操作数在共享内存',
      '可以减少共享内存带宽需求',
      '需要特定的数据准备（UTCCP）'
    ],
    examples: [
      {
        code: 'Tensor tQ = tiled_mma_P.get_slice(_0{}).make_fragment_A(shape_q);\ntQ.data().get() = tmem_cols::Q;  // 设置TMEM地址\nTensor sK = make_tensor(make_smem_ptr(smem_k), layout_k);\nTensor tP = partition_fragment_C(tiled_mma_P, shape_p);\n\nku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);  // P = Q × K^T',
        description: '执行混合内存层级的MMA'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/helpers.cuh'
  },
  
  {
    name: 'SM100_MMA_F16BF16_WS_TS_NOELECT',
    category: 'flashmla',
    subcategory: 'UMMA矩阵乘法',
    order: 122,
    description: 'SM100架构（Blackwell）的专用MMA操作，支持FP16和BF16混合精度计算。WS_TS表示Warp-Specialized Tensor-Shared数据流，NOELECT表示不需要线程选举。',
    usage: 'Blackwell架构上的高性能矩阵乘法，支持混合精度（FP16和BF16），利用新架构的特性提高吞吐量。',
    notes: [
      '仅在SM100（Blackwell）架构可用',
      '支持FP16和BF16混合精度',
      'WS表示warp专用化，不同warp执行不同任务'
    ],
    examples: [
      {
        code: 'SM100_MMA_F16BF16_WS_TS_NOELECT::fma(\n  acc_fragment,\n  a_fragment,  // FP16\n  b_fragment,  // BF16\n  acc_fragment\n);',
        description: 'Blackwell混合精度MMA'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/umma.cuh'
  },
  
  {
    name: 'SM100_MMA_F16BF16_WS_SS_NOELECT',
    category: 'flashmla',
    subcategory: 'UMMA矩阵乘法',
    order: 123,
    description: 'SM100架构的另一种MMA操作变体，使用不同的数据流模式。WS_SS表示Warp-Specialized Shared-Shared，两个操作数都来自共享内存。',
    usage: '根据具体计算需求选择的MMA变体，当两个操作数都在共享内存中时可能更优。',
    notes: [
      '两个操作数都来自共享内存',
      '可能有不同的性能特征',
      '根据数据流选择合适的变体'
    ],
    examples: [
      {
        code: 'SM100_MMA_F16BF16_WS_SS_NOELECT::fma(\n  acc_fragment,\n  smem_a_fragment,\n  smem_b_fragment,\n  acc_fragment\n);',
        description: 'Blackwell共享内存MMA'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/umma.cuh'
  },
  
  // 同步原语
  {
    name: 'ku::umma_arrive_noelect',
    category: 'flashmla',
    subcategory: '同步原语',
    order: 130,
    description: 'UMMA操作上下文中的同步原语，用于线程到达同步点但不需要选举领导线程。该函数通过tcgen05.commit指令提交UMMA操作，并在屏障上注册到达事件。',
    signature: 'CUTE_DEVICE void umma_arrive_noelect(transac_bar_t &bar);',
    usage: '减少同步开销，所有参与线程平等执行，适用于不需要单线程特殊处理的同步场景。在FlashMLA中用于UMMA计算完成后的同步。',
    parameters: [
      { name: 'bar', type: 'transac_bar_t&', description: '事务屏障对象的引用，用于同步UMMA操作' }
    ],
    notes: [
      '比elect_one_sync开销更小',
      '所有线程执行相同的代码路径',
      '使用PTX指令tcgen05.commit.cta_group::1.mbarrier::arrive::one'
    ],
    examples: [
      {
        code: 'ku::umma_arrive_noelect(plan.bar_qk_done[buf_idx]);\n// 所有线程在此同步，无需选举',
        description: '无选举的同步点'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh'
  },
  
  {
    name: 'arrive_and_expect_tx',
    category: 'flashmla',
    subcategory: '同步原语',
    order: 131,
    description: '屏障机制的一部分，线程信号自己已到达同步点并等待指定数量的字节数据传输完成。这是一种更灵活的同步机制，可以等待异步操作（如TMA）而不仅仅是线程。',
    signature: 'void arrive_and_expect_tx(barrier_t* barrier, size_t transaction_bytes);',
    usage: '协调多个异步操作，实现复杂的同步模式。例如等待多个TMA传输完成后再继续计算。FlashMLA中用于等待K、V数据的TMA加载。',
    parameters: [
      { name: 'barrier', type: 'barrier_t*', description: '指向屏障对象的指针' },
      { name: 'transaction_bytes', type: 'size_t', description: '期望传输的字节数' }
    ],
    notes: [
      '可以等待异步操作（如TMA）',
      '比简单的线程屏障更灵活',
      '传输完成后会自动递减屏障计数'
    ],
    examples: [
      {
        code: 'plan.bar_k_ready[buf_idx].arrive_and_expect_tx(B_TOPK * D_K * sizeof(bf16));\n// 发起TMA传输\ntma_load_k(...);\n// 等待传输完成\nplan.bar_k_ready[buf_idx].wait(phase);',
        description: '等待异步TMA传输完成'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/barrier.cuh'
  },
  
  {
    name: 'complete_transaction',
    category: 'flashmla',
    subcategory: '同步原语',
    order: 132,
    description: '信号一个事务或任务的完成，递减屏障的等待计数器。当计数器归零时，所有等待该屏障的线程将被唤醒。',
    signature: 'void complete_transaction(barrier_t* barrier);',
    usage: '与arrive_and_expect_tx配合，形成完整的异步任务协调机制。手动信号某个任务的完成。',
    parameters: [
      { name: 'barrier', type: 'barrier_t*', description: '指向屏障对象的指针' }
    ],
    notes: [
      '通常由硬件自动调用（如TMA完成时）',
      '也可以手动调用以信号软件任务完成',
      '每次调用递减计数器'
    ],
    examples: [
      {
        code: '// 手动完成一个事务\ndo_some_work();\ncomplete_transaction(&barrier);',
        description: '手动信号事务完成'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/barrier.cuh'
  },
  
  {
    name: 'elect_one_sync',
    category: 'flashmla',
    subcategory: '同步原语',
    order: 133,
    description: '从一组线程中选举一个单独的线程来执行特定任务，同时确保所有线程都已同步。这是一种常用的模式，用于避免不必要的重复工作。',
    signature: 'CUTE_DEVICE bool elect_one_sync();',
    usage: '避免不必要的重复工作，用于执行只能由单个线程完成的操作，例如初始化共享内存、发起TMA传输等。',
    returns: '被选中的线程返回true，其他线程返回false',
    notes: [
      '包含隐式同步',
      '通常选择lane 0作为领导线程',
      '用于单线程任务'
    ],
    examples: [
      {
        code: 'if (elect_one_sync()) {\n  // 只有一个线程执行\n  fence_barrier_init(&barrier, expected_count);\n}\n__syncthreads();',
        description: '选举一个线程初始化屏障'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/arch/arch.h'
  },
  
  {
    name: 'transac_bar_t',
    category: 'flashmla',
    subcategory: '同步原语',
    order: 134,
    description: '事务屏障（transaction barrier）的数据类型，持有屏障的状态信息。事务屏障用于协调异步操作，可以等待多个事务完成。',
    usage: '在共享内存中分配，供所有线程访问的同步状态。用于协调TMA等异步操作。',
    notes: [
      '必须在共享内存中分配',
      '包含计数器和状态信息',
      '与arrive_and_expect_tx配合使用'
    ],
    examples: [
      {
        code: '__shared__ transac_bar_t barrier;\n\nif (threadIdx.x == 0) {\n  fence_barrier_init(&barrier, expected_tx_count);\n}',
        description: '声明和初始化事务屏障'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/barrier.cuh'
  },
  
  // 内存屏障
  {
    name: 'cutlass::arch::fence_view_async_tmem_load',
    category: 'flashmla',
    subcategory: '内存屏障',
    order: 140,
    description: '内存屏障（memory fence），确保异步加载到TMEM的数据对后续操作可见。这是一种同步原语，强制刷新写缓冲区，确保内存一致性。',
    signature: 'CUTE_DEVICE void fence_view_async_tmem_load();',
    usage: '在异步加载（如UTCCP）完成后调用，强制刷新写缓冲区，确保数据对所有线程可见后再进行计算。',
    notes: [
      '这是内存一致性保证',
      '必须在读取异步加载的数据前调用',
      '有一定的性能开销'
    ],
    examples: [
      {
        code: 'plan.bar_q_utccp.wait(phase);\ncutlass::arch::fence_view_async_tmem_load();\n// 现在可以安全使用TMEM中的Q数据',
        description: '确保异步加载数据可见'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/arch/memory_sm90.hpp'
  },
  
  {
    name: 'fence_view_async_shared',
    category: 'flashmla',
    subcategory: '内存屏障',
    order: 141,
    description: '通用的共享内存异步操作内存屏障。与fence_view_async_tmem_load类似，但适用于更广泛的异步共享内存操作。',
    usage: '确保所有挂起的异步写操作都已完成并可见，用于各种异步共享内存操作后的同步。',
    notes: [
      '比fence_view_async_tmem_load更通用',
      '确保所有异步写操作可见',
      '在读取异步写入的数据前必须调用'
    ],
    examples: [
      {
        code: '// 异步写入共享内存\nasync_write_smem(...);\nfence_view_async_shared();\n// 现在可以安全读取',
        description: '同步异步共享内存操作'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/arch/memory_sm90.hpp'
  },
  
  {
    name: 'ku::tcgen05_after_thread_sync',
    category: 'flashmla',
    subcategory: '内存屏障',
    order: 142,
    description: '在特定tensor core生成指令（tcgen05）后进行线程同步的专用原语。这是针对特定硬件指令的同步机制，确保UTCCP或UMMA操作完成后的数据可见性。',
    signature: 'CUTE_DEVICE void tcgen05_after_thread_sync();',
    usage: '确保特殊计算模式中的数据依赖关系正确处理，在tcgen05相关指令后同步线程。FlashMLA在UTCCP完成后调用此函数。',
    notes: [
      '针对SM100架构的tcgen05指令',
      '确保数据依赖正确',
      '在UTCCP或UMMA操作后调用'
    ],
    examples: [
      {
        code: 'plan.bar_q_utccp.wait(phase);\nku::tcgen05_after_thread_sync();\n// 现在可以安全使用TMEM中的数据',
        description: 'tcgen05指令后同步'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh'
  },
  
  // 特殊内存操作
  {
    name: 'ku::tma_gather4',
    category: 'flashmla',
    subcategory: '特殊内存操作',
    order: 150,
    description: '使用TMA的gather操作，从全局内存加载非连续的数据。Gather操作可以根据索引数组从不同位置收集数据，适用于稀疏或不规则访问模式。',
    usage: '处理稀疏数据或不规则访问模式，例如在稀疏注意力中加载非连续的K、V值。',
    parameters: [
      { name: 'dst', type: 'Tensor&', description: '目标共享内存张量' },
      { name: 'src', type: 'Tensor const&', description: '源全局内存张量' },
      { name: 'indices', type: 'int*', description: '索引数组，指定要收集的元素位置' },
      { name: 'barrier', type: 'barrier_t*', description: '同步屏障' }
    ],
    notes: [
      'gather4表示一次gather 4个元素',
      '适用于稀疏访问模式',
      '比连续访问慢，但比多次单独加载快'
    ],
    examples: [
      {
        code: 'int indices[4] = {0, 5, 10, 15};\nku::tma_gather4(\n  smem_tensor,\n  gmem_tensor,\n  indices,\n  &barrier\n);',
        description: '使用TMA gather加载非连续数据'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/tma.cuh'
  },
  
  {
    name: 'ku::tmem_ld_32dp32bNx',
    category: 'flashmla',
    subcategory: '特殊内存操作',
    order: 151,
    description: '专用的TMEM加载操作，加载32字节数据路径（32dp）乘以N个32位元素的tile。这是一个优化的批量加载指令，用于从TMEM读取数据。',
    usage: '针对特定数据布局或硬件指令的优化加载，一次加载多个32位元素。在FlashMLA中用于从TMEM读取中间结果。',
    notes: [
      '32dp表示32字节数据路径',
      'N是加载的元素数量',
      '针对SM100架构优化'
    ],
    examples: [
      {
        code: 'ku::tmem_ld_32dp32bNx<4>(\n  dst_fragment,\n  tmem_ptr\n);  // 加载4个32位元素',
        description: '批量加载TMEM数据'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh'
  },
  
  {
    name: 'TMA::CacheHintSm90::EVICT_LAST',
    category: 'flashmla',
    subcategory: '特殊内存操作',
    order: 152,
    description: 'TMA操作在SM90架构上的缓存提示，建议数据在缓存中保留尽可能长的时间。这是一种缓存策略，告诉硬件该数据会被多次访问，应优先保留在缓存中。',
    usage: '优化会被多次访问的数据的缓存策略，例如在多个计算阶段都需要的K、V矩阵。',
    notes: [
      '这是性能优化提示',
      '不影响正确性',
      '适用于会被重复访问的数据'
    ],
    examples: [
      {
        code: 'auto tma_load = cute::make_tma_copy(\n  SM90_TMA_LOAD{},\n  gmem_tensor,\n  smem_layout,\n  TMA::CacheHintSm90::EVICT_LAST\n);',
        description: '创建带缓存提示的TMA加载'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/copy_traits_sm90_tma.hpp'
  },
  
  // 数据类型转换
  {
    name: '__float22bfloat162_rn',
    category: 'flashmla',
    subcategory: '数据类型转换',
    order: 160,
    description: '将两个float值转换为两个bfloat16值，使用round-to-nearest-even舍入模式。BFloat16是一种16位浮点格式，保留了float32的指数范围但减少了尾数精度，适用于深度学习。',
    signature: '__nv_bfloat162 __float22bfloat162_rn(float x, float y);',
    usage: '深度学习中的精度转换，减少内存和带宽需求。FlashMLA使用BF16来平衡精度和性能。',
    parameters: [
      { name: 'x', type: 'float', description: '第一个要转换的float值' },
      { name: 'y', type: 'float', description: '第二个要转换的float值' }
    ],
    returns: '返回包含两个bfloat16值的__nv_bfloat162结构',
    notes: [
      'BFloat16保留float32的指数范围',
      '尾数精度从23位减少到7位',
      '适用于深度学习，对精度损失不敏感'
    ],
    examples: [
      {
        code: 'float a = 3.14159f, b = 2.71828f;\n__nv_bfloat162 bf16_pair = __float22bfloat162_rn(a, b);\n// bf16_pair包含两个bfloat16值',
        description: '转换两个float为bfloat16'
      }
    ],
    sourceLink: 'https://docs.nvidia.com/cuda/cuda-math-api/group__CUDA__MATH__INTRINSIC__CAST.html'
  },

  // ==================== C++语言特性 ====================
  // 类型推导和别名
  {
    name: 'decltype',
    category: 'cpp',
    subcategory: '类型推导',
    order: 200,
    description: 'C++11引入的关键字，用于查询表达式的类型。在泛型编程中，decltype可以推导复杂表达式的类型，避免手动指定类型。',
    signature: 'decltype(expression)',
    usage: 'FlashMLA模板代码中获取由模板参数和操作决定的中间类型，例如推导张量操作的返回类型。',
    parameters: [
      { name: 'expression', type: 'any', description: '要查询类型的表达式，不会被实际求值' }
    ],
    returns: '返回expression的类型',
    notes: [
      'expression不会被实际求值，只推导类型',
      '保留表达式的值类别（左值/右值）',
      '常与auto配合使用'
    ],
    examples: [
      {
        code: 'auto tensor_a = make_tensor(...);\nauto tensor_b = make_tensor(...);\n\n// 推导乘法结果的类型\nusing ResultType = decltype(tensor_a * tensor_b);\nResultType result;',
        description: '使用decltype推导类型'
      }
    ],
    sourceLink: 'https://en.cppreference.com/w/cpp/language/decltype'
  },
  
  {
    name: 'using',
    category: 'cpp',
    subcategory: '类型别名',
    order: 201,
    description: 'C++11引入的关键字，用于创建类型别名。相比typedef，using支持模板化的类型别名，语法更清晰。',
    signature: 'using AliasName = Type;',
    usage: '为复杂的模板实例化类型创建简洁、有意义的名称，提高代码可读性。FlashMLA中大量使用using定义类型别名。',
    notes: [
      '支持模板别名（typedef不支持）',
      '语法比typedef更直观',
      '推荐在现代C++中使用using而非typedef'
    ],
    examples: [
      {
        code: '// 简单类型别名\nusing ElementType = cutlass::half_t;\n\n// 模板别名\ntemplate<typename T>\nusing TensorPtr = cute::Tensor<T, cute::Layout<...>>;\n\n// 使用别名\nTensorPtr<float> my_tensor;',
        description: '使用using创建类型别名'
      }
    ],
    sourceLink: 'https://en.cppreference.com/w/cpp/language/type_alias'
  },
  
  // 错误检查和调试
  {
    name: 'CUTE_INVALID_CONTROL_PATH',
    category: 'cpp',
    subcategory: '错误检查',
    order: 210,
    description: 'CuTe库提供的宏，用于标记程序中不应该被执行到的代码路径。如果执行到这个宏，会触发断言失败，帮助开发者发现逻辑错误。',
    usage: '确保代码不会进入无效的逻辑分支，保证内核的正确性。用于switch语句的default分支或不应到达的else分支。',
    notes: [
      '仅在调试模式下有效',
      '发布模式下可能被优化掉',
      '帮助捕获逻辑错误'
    ],
    examples: [
      {
        code: 'switch (mode) {\n  case Mode::A:\n    handle_a();\n    break;\n  case Mode::B:\n    handle_b();\n    break;\n  default:\n    CUTE_INVALID_CONTROL_PATH("Unknown mode");\n}',
        description: '标记不应到达的代码路径'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cute/util/debug.hpp'
  },
  
  {
    name: 'CUTLASS_CUDA_DRIVER_WRAPPER_CALL',
    category: 'cpp',
    subcategory: '错误检查',
    order: 211,
    description: 'CUTLASS库提供的宏，用于包装CUDA驱动API的调用并检查错误。该宏会自动检查API返回值，如果失败则打印详细的错误信息。',
    usage: '简化错误检查过程，提供详细的调试信息。包装cuMemAlloc、cuLaunchKernel等驱动API调用。',
    notes: [
      '仅用于CUDA驱动API（cu*函数）',
      '自动检查返回值',
      '失败时提供文件名、行号等信息'
    ],
    examples: [
      {
        code: 'CUdeviceptr d_ptr;\nCUTLASS_CUDA_DRIVER_WRAPPER_CALL(\n  cuMemAlloc(&d_ptr, size)\n);\n// 如果cuMemAlloc失败，会自动报错',
        description: '包装CUDA驱动API调用'
      }
    ],
    sourceLink: 'https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/cuda_host_adapter.hpp'
  },
  
  {
    name: 'KU_CUDA_CHECK',
    category: 'cpp',
    subcategory: '错误检查',
    order: 212,
    description: 'FlashMLA项目自定义的错误检查宏，包装CUDA运行时API调用。与CUTLASS_CUDA_DRIVER_WRAPPER_CALL类似，但用于运行时API（cuda*函数）。',
    usage: '检查CUDA运行时API返回值，如果失败则打印错误信息并终止程序。用于cudaMalloc、cudaMemcpy等运行时API。',
    notes: [
      '用于CUDA运行时API（cuda*函数）',
      '失败时打印错误并终止',
      '提供详细的调试信息'
    ],
    examples: [
      {
        code: 'float* d_data;\nKU_CUDA_CHECK(cudaMalloc(&d_data, size));\nKU_CUDA_CHECK(cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice));',
        description: '检查CUDA运行时API调用'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/cuda_utils.cuh'
  },
  
  {
    name: 'TRAP_ONLY_DEVICE_ASSERT',
    category: 'cpp',
    subcategory: '错误检查',
    order: 213,
    description: '设备端断言宏，用于在GPU代码中进行条件检查。如果条件为假，会触发trap指令，导致kernel终止并报告错误。',
    usage: '调试时捕获设备端的逻辑错误，例如检查数组索引是否越界、指针是否为空等。',
    notes: [
      '仅在设备代码中有效',
      '触发trap会终止kernel',
      '帮助调试设备端错误'
    ],
    examples: [
      {
        code: '__global__ void kernel(float* data, int size) {\n  int idx = blockIdx.x * blockDim.x + threadIdx.x;\n  TRAP_ONLY_DEVICE_ASSERT(idx < size, "Index out of bounds");\n  data[idx] = compute(idx);\n}',
        description: '设备端断言检查'
      }
    ],
    sourceLink: 'https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/kerutils/include/kerutils/device/assert.cuh'
  },
];

// 按order字段排序
apiData.sort((a, b) => a.order - b.order);
