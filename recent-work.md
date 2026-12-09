# Recent work

[← Profile](https://github.com/chl170730)

### When is a remote KV-cache hit slower than recomputing?

I'm looking at what happens when a cache hit depends on a slow storage node. In my vLLM, LMCache and Mooncake setup, I compared cache retrieval against recomputing the prompt and used a cold run to check that the retrieved cache was correct. The next question is when to stop waiting and recompute, without wasting GPU time when the transfer is actually about to finish.

[Debugging notes and results](https://github.com/chl170730/lmcache-kv-load-debugging)

### vLLM: KV-cache offloading

I'm tracing how vLLM moves cached blocks between CPU and GPU when tensor-parallel layouts differ. My next benchmark will compare transfer backends under concurrent decoding and measure both copy time and end-to-end serving latency.

In a separate review of vLLM's peer-to-peer offloading code, I found two cases where a failed operation could affect another request. I shared tests and logs, and the author addressed both cases and added regression tests.

[Offloading tracker](https://github.com/vllm-project/vllm/issues/61886) · [My review](https://github.com/vllm-project/vllm/pull/72638#issuecomment-7511969685) · [Author's follow-up](https://github.com/vllm-project/vllm/pull/72638#issuecomment-7513851318)

### Notes: From Softmax to Linear Attention

A derivation of kernel-based linear attention from matrix associativity, including a Taylor feature-map example, causal state updates, and the implications for inference caching.

[English](./notes/linear-attention-en.md) · [中文](./notes/linear-attention-zh.md)
