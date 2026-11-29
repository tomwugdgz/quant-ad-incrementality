"""Laya 快思维决策引擎客户端（System 1）。

Laya 不是生成式 LLM：一次前向传播输出 choice / score / noul 三类结构化答案，
返回带校准概率的判断，不生成文字，因此没有解析失败与文本幻觉。

契约来源（已核对 2026-11-29）：
- https://laya-ai.com/zh/laya-api
- https://github.com/NandhaKishorM/laya  (Apache-2.0)

接口：GET /health ；POST /v1/systemone
返回示例：
{
  "answers": {
    "capacity_action": {"type":"choice","choice":"scale",
      "probabilities":{"scale":0.91,...},"confidence":0.4,"answer_confidence":0.91},
    "confidence_level": {"type":"score","score":2.1,"legend":{...},"probabilities":{...}},
    "worth_preorder": {"type":"noul","noul":0.83}
  },
  "usage": {"input_tokens":74,"output_tokens":0},
  "routing": {"model":"multilingual","reason":"non-English text"}
}
注意：官方文档明确要求用 answer_confidence 做自动执行判断，不要用 confidence。
"""
from __future__ import annotations

import time
from typing import Dict

import requests

from config import (
    LAYA_API_KEY,
    LAYA_BASE_URL,
    LAYA_HEALTH_CACHE_SECONDS,
    LAYA_LANG,
    LAYA_MODEL,
    LAYA_TIMEOUT_SECONDS,
)


class LayaUnavailable(Exception):
    """Laya 服务不可达或返回不符合契约。上层必须降级，不得伪造判断。"""


class LayaClient:
    def __init__(
        self,
        base_url: str = LAYA_BASE_URL,
        api_key: str = LAYA_API_KEY,
        model: str = LAYA_MODEL,
        lang: str = LAYA_LANG,
        timeout: float = LAYA_TIMEOUT_SECONDS,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.lang = lang
        self.timeout = timeout
        self._health_at = 0.0
        self._healthy = False

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health(self, force: bool = False) -> bool:
        """带缓存的健康探测，避免每次请求都打 /health。"""
        now = time.monotonic()
        if not force and now - self._health_at < LAYA_HEALTH_CACHE_SECONDS:
            return self._healthy
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=self.timeout)
            self._healthy = resp.status_code == 200
        except Exception:
            self._healthy = False
        self._health_at = now
        return self._healthy

    def predict(self, state: str, questions: Dict) -> Dict:
        """一次前向拿下全部问题。questions 与返回 answers 的键一一对应。"""
        payload = {"state": state, "questions": questions}
        if self.model:
            payload["model"] = self.model
        if self.lang:
            payload["lang"] = self.lang

        started = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/v1/systemone",
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise LayaUnavailable(f"无法连接 Laya（{self.base_url}）：{exc}") from exc
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        if resp.status_code == 401:
            raise LayaUnavailable("Laya 401：API Key 缺失或错误")
        if resp.status_code == 422:
            raise LayaUnavailable("Laya 422：问题对模型无效，检查选项文字是否过长")
        if resp.status_code != 200:
            raise LayaUnavailable(f"Laya HTTP {resp.status_code}：{resp.text[:200]}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise LayaUnavailable("Laya 返回不是合法 JSON") from exc
        if not isinstance(data.get("answers"), dict):
            raise LayaUnavailable("Laya 返回缺少 answers 字段")

        return {
            "answers": data["answers"],
            "usage": data.get("usage", {}),
            "routing": data.get("routing", {}),
            "model": data.get("model", ""),
            "latency_ms": latency_ms,
        }


_default_client = LayaClient()


def get_client() -> LayaClient:
    return _default_client
