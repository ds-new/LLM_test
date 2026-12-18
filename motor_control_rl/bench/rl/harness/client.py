"""仅从环境读取连接信息；标准库客户端，无 SDK 依赖。"""
import json
import os
import time
import urllib.error
import urllib.request


def sampling_extra(extra):
    """v6.2：请求体里可选的采样参数。只许 top_p（0 < top_p ≤ 1 的数）与 top_k（−1 或正整数）；其它键或越界值 ValueError。
    服务端（vLLM，--generation-config 缺省 auto）在请求没给时会用模型 generation_config.json 里的 top_k / top_p，
    要与训练 rollout 的采样条件一致就必须在请求里显式给出。None 或空 dict → 不加任何键。"""
    if extra is None:
        return {}
    if not isinstance(extra, dict):
        raise ValueError("extra 必须是 dict（只许 top_p、top_k）")
    for name, value in extra.items():
        if name == "top_p":
            valid = type(value) in (int, float) and 0 < value <= 1
        elif name == "top_k":
            valid = type(value) is int and (value == -1 or value >= 1)
        else:
            raise ValueError("extra 只许 top_p、top_k，不许 %r" % (name,))
        if not valid:
            raise ValueError("extra.%s 越界：%r" % (name, value))
    return dict(extra)


def complete(messages, temperature=0., max_tokens=2048, n=1, timeout=60., retries=2, extra=None, meta=None):
    """meta（v6.2，可选）：调用方给一个 dict，成功返回前写入 meta['attempts']（实际发出的请求次数，≥ 1）与
    meta['elapsed_s']（从第一次发出到拿到合法响应的秒数，含重发之间的等待）。重发会得到重新采样的回答，
    调用方据此记录哪些结果来自重发。不给 meta 时行为与返回值不变；失败（抛异常）时不写 meta。"""
    if not (0 <= temperature <= 2 and 1 <= max_tokens <= 131072 and 1 <= n <= 32
            and 0 < timeout <= 600 and 0 <= retries <= 5):
        raise ValueError("客户端参数越界")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("meta 必须是 dict")
    sampling = sampling_extra(extra)        # 为空（缺省）时请求体与此前逐字节相同
    base, model, key = (os.environ[name] for name in
                        ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"))
    body = json.dumps(dict(model=model, messages=messages, temperature=temperature,
                           max_tokens=max_tokens, n=n, **sampling)).encode()
    request = urllib.request.Request(base.rstrip("/") + "/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    started = time.monotonic()
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read(16_000_001))
            choices = data["choices"]
            outputs = [dict(content=item["message"]["content"], finish_reason=item.get("finish_reason"))
                       for item in sorted(choices, key=lambda c: c["index"])]
            if len(outputs) != n or not all(isinstance(x["content"], str) and (x["finish_reason"] is None or isinstance(x["finish_reason"], str)) for x in outputs):
                raise ValueError("invalid_response")
            if meta is not None:
                meta.update(attempts=attempt + 1, elapsed_s=time.monotonic() - started)
            return outputs
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            if not retryable or attempt == retries:
                raise RuntimeError("chat_http_error") from None
        except (OSError, ValueError, KeyError, TypeError):
            if attempt == retries:
                raise RuntimeError("chat_transport_or_response_error") from None
        time.sleep(min(2 ** attempt, 8))
