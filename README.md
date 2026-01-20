# FlashMLA API 参考文档

这是一个交互式的FlashMLA API参考文档网站，涵盖了FlashMLA高性能多头稀疏注意力内核库的所有核心API。

## 📚 文档内容

本文档包含**46个API**的详细说明，分为四大类别：

- **CUDA原生指令**（5个）：atomicAdd、__shfl_sync、__ldg等核心GPU并行编程原语
- **CUTLASS/CuTe库**（15个）：make_shape、make_tensor、cute::copy等张量操作和TMA内存加速器
- **FlashMLA特有**（21个）：UMMA操作、专用布局、同步原语等FlashMLA核心实现
- **C++语言特性**（6个）：decltype、using等模板元编程和错误检查宏

每个API都包含：
- 详细的函数签名
- 完整的参数说明（类型、可选性、默认值）
- 返回值描述
- 在FlashMLA中的应用场景
- 注意事项
- 实际代码示例
- GitHub源代码链接

## 🚀 快速开始

### 安装依赖

```bash
pnpm install
```

### 启动开发服务器

```bash
pnpm dev
```

访问 http://localhost:5173 查看文档。

### 构建生产版本

```bash
pnpm build
```

## 🎨 特性

- **智能搜索**：实时搜索API名称和描述
- **分类筛选**：按CUDA、CUTLASS、FlashMLA、C++四大类别快速筛选
- **子分类组织**：相关API按功能分组（如原子操作、Warp级通信、数据传输等）
- **源代码链接**：每个API都可以直接跳转到GitHub查看完整实现
- **响应式设计**：完美适配桌面和移动设备
- **新现代主义风格**：优雅的视觉设计，清晰的信息层次

## 📖 参考资源

- [FlashMLA GitHub仓库](https://github.com/deepseek-ai/FlashMLA)
- [CUTLASS GitHub仓库](https://github.com/NVIDIA/cutlass)
- [CUDA编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [PyTorch文档](https://docs.pytorch.org/docs/stable/index.html)（格式参考）

## 🛠️ 技术栈

- **React 19** + **TypeScript**
- **Vite** - 快速构建工具
- **Tailwind CSS 4** - 现代CSS框架
- **shadcn/ui** - 高质量UI组件
- **Wouter** - 轻量级路由

## 📝 许可证

MIT License

## 🙏 致谢

感谢DeepSeek团队开源的FlashMLA项目，以及NVIDIA的CUTLASS库。
