# Hi, I'm Honglei Chen

I'm a master's student in the Défago Lab at Institute of Science Tokyo. I work on LLM inference systems, with a focus on distributed KV caching and GPU–CPU data movement.

### Selected work

- **vLLM · KV-cache offloading review** — Found two request-isolation bugs and shared tests and logs. The PR author addressed both in a follow-up patch and added regression tests. [My review](https://github.com/vllm-project/vllm/pull/72638#issuecomment-7511969685) · [Author's response](https://github.com/vllm-project/vllm/pull/72638#issuecomment-7513851318)
- **vLLM + LMCache + Mooncake · Cache correctness investigation** — Traced incorrect outputs on cache hits by comparing GPU cache contents against a cold run. [Investigation and results](https://github.com/chl170730/lmcache-kv-load-debugging)

I'm currently exploring when fetching remote KV is slower than recomputing it.

### Side quest: AI Tank Arena

![Pixel tanks with ChatGPT, Claude, Gemini and DeepSeek badges fire Python, Go, Rust and C++ icons](./ai-tank-arena-v2.gif)
