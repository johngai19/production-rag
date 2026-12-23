"""统一的生成模型调用：OpenAI 兼容的对话接口。

切换模型只改三个环境变量：PRAG_LLM_BASE_URL、PRAG_LLM_MODEL、PRAG_LLM_API_KEY。
默认指向本地 Ollama 上的 LFM3-1.7B；接入云端服务时换成对方的 OpenAI 兼容端点即可，
代码不需要改动。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    base_url: str = field(default_factory=lambda: os.environ.get("PRAG_LLM_BASE_URL", "http://localhost:11434/v1"))
    model: str = field(default_factory=lambda: os.environ.get("PRAG_LLM_MODEL", "lfm3:1.7b"))
    api_key: str = field(default_factory=lambda: os.environ.get("PRAG_LLM_API_KEY", "ollama"))
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 120.0
    # 带思考模式的小模型（如 LFM3-1.7B）默认先输出思考过程，查询加工这类短任务不需要，
    # 设为 "none" 关闭；云端模型不支持该参数时留空。
    reasoning_effort: str | None = field(default_factory=lambda: os.environ.get("PRAG_LLM_REASONING", "none") or None)


class LLM:
    """最小的对话封装：输入提示，返回文本；记录每次调用的耗时，供监控与超时设置使用。"""

    def __init__(self, config: LLMConfig | None = None):
        from openai import OpenAI

        self.config = config or LLMConfig()
        self.client = OpenAI(base_url=self.config.base_url, api_key=self.config.api_key,
                             timeout=self.config.timeout)
        self.last_latency = 0.0

    def __call__(self, prompt: str, system: str | None = None, **kw) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        t = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.config.model, messages=msgs,
            temperature=kw.get("temperature", self.config.temperature),
            max_tokens=kw.get("max_tokens", self.config.max_tokens),
            **({"reasoning_effort": self.config.reasoning_effort} if self.config.reasoning_effort else {}))
        self.last_latency = time.perf_counter() - t
        from .parsing.pdf_text import normalize_text

        # 模型输出同样做字符规范化：小模型常把连字符写成 U+2011，型号校验会因此失败
        return normalize_text(resp.choices[0].message.content or "").strip()
