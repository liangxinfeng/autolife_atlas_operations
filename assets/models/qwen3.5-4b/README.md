# Qwen3.5-4B 物体交互模型

`./deploy` 校验并恢复语言模型和视觉投影器。权重来自 [ggml-org/Qwen3.5-4B-GGUF 固定版本](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d974efc48399cb58957ad49c8b26bf5a109c)。

随包运行器由 [llama.cpp 源码提交 0bc838c](https://github.com/ggml-org/llama.cpp/tree/0bc838c75ca2daedab8791077f954a0b8eff0c15) 构建，许可见 [LICENSE](LICENSE)。此构建用于 343 的 Linux x86-64 环境，CUDA 架构为 8.9，依赖系统提供的 CUDA 13 运行库及驱动。其它平台可从同一提交构建兼容的 `llama-server`，将它和所需共享库放入 `bin/`。
