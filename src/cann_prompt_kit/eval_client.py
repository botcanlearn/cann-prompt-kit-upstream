"""HTTP client for cann-eval-web /api/v1/{submit, jobs, jobs/.../result}.

用 stdlib urllib + asyncio.to_thread (避免引入 httpx/aiohttp 依赖). 为 try_kernel
loop 提供 async submit + 轮询. cann-eval-web 部署见 cann-evel-web/README.md.

Contract:
  POST /api/v1/submit  multipart: files=<op>.txt, device_id=N, alias=S → 202 {job_id, ...}
  GET  /api/v1/jobs/<id>          → {status, phase, ...}
  GET  /api/v1/jobs/<id>/result   → {ops: [{verdict, case_pass, case_total, ...}]}
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalVerdict:
    job_id: str
    op: str
    verdict: str = "unknown"        # passed / accuracy_fail / compile_fail / runtime_fail / timeout_fail / anti_hack_fail / eval_aborted
    case_pass: int = 0
    case_total: int = 0
    score: float | None = None       # cann-bench 评测得分 (0-100), 无则 None
    summary: str = ""                # 摘要 (失败时含完整 error_context)
    raw: dict = field(default_factory=dict)
    error: str | None = None         # client side error (网络 / 解析)


def _multipart_encode(fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> tuple[bytes, str]:
    """简易 multipart/form-data encoder. files 形如 {field_name: (filename, content)}."""
    boundary = f"----cpk{int(time.time()*1000)}"
    lines: list[bytes] = []
    for name, val in fields.items():
        lines.append(f"--{boundary}".encode())
        lines.append(f'Content-Disposition: form-data; name="{name}"'.encode())
        lines.append(b"")
        lines.append(val.encode("utf-8"))
    for name, (fname, content) in files.items():
        lines.append(f"--{boundary}".encode())
        lines.append(f'Content-Disposition: form-data; name="{name}"; filename="{fname}"'.encode())
        lines.append(b"Content-Type: text/plain")
        lines.append(b"")
        lines.append(content if isinstance(content, bytes) else content.encode("utf-8"))
    lines.append(f"--{boundary}--".encode())
    lines.append(b"")
    body = b"\r\n".join(lines)
    return body, f"multipart/form-data; boundary={boundary}"


def _http_post_multipart(url: str, fields: dict[str, str], files: dict[str, tuple[str, bytes]],
                         timeout: float = 30.0) -> dict:
    body, content_type = _multipart_encode(fields, files)
    req = urllib.request.Request(url, data=body, method="POST",
                                  headers={"Content-Type": content_type})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get(url: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _summarize_op_result(op_result: dict) -> str:
    """从 result.ops[0] 提取一句给模型看的关键摘要.

    cann-eval-web 给每个 op 已经聚合了 first_error / summary 字段, 优先用. 兜底
    扫 raw.cases 找第一个 status=='failed' 的 error_msg (cann_bench backend 形态).
    用 try/except 包整段, 任何异常都不该 break try_kernel 工具.
    """
    # verdict / cases / score 已由 _format_verdict_text 单独展示, 这里只给错误细节,
    # 避免在 agent 文案里重复。
    parts: list[str] = []
    try:
        if op_result.get("verdict", "unknown") == "passed":
            return ""

        # 优先用 eval-web 抓好的完整 error_context (所有 error 行 ±10 行); 没有再退回
        # first_error / summary, 最后兜底扫 raw.cases。
        err_ctx = op_result.get("error_context")
        if err_ctx:
            return "error_context:\n" + err_ctx

        first_err = op_result.get("first_error") or op_result.get("summary")
        if first_err:
            parts.append(f"first_error: {first_err}")
        raw = op_result.get("raw") or {}
        if isinstance(raw, dict):
            cases = raw.get("cases") or []
            if isinstance(cases, list):
                for c in cases:
                    if isinstance(c, dict) and c.get("status") == "failed":
                        emsg = c.get("error_msg") or c.get("error")
                        if emsg:
                            parts.append(f"case[{c.get('case_id', '?')}] error: {emsg}")
                            break
            # MKB backend 兜底
            errs = raw.get("errors")
            if errs:
                parts.append(f"errors: {errs}")
    except Exception as e:  # noqa: BLE001 - summary 异常不该 break try_kernel
        parts.append(f"(summary error: {type(e).__name__}: {e})")
    return " | ".join(parts) or "(no error detail)"


def submit_and_wait_sync(
    base_url: str,
    op: str,
    txt_content: str,
    *,
    alias: str,
    device_id: int,
    poll_interval: float = 5.0,
    timeout: float = 600.0,
) -> EvalVerdict:
    """同步版 submit + 轮询. 给 async wrapper 用 asyncio.to_thread 调."""
    base = base_url.rstrip("/")
    try:
        resp = _http_post_multipart(
            f"{base}/api/v1/submit",
            fields={"device_id": str(device_id), "alias": alias},
            files={"files": (f"{op}.txt", txt_content)},
        )
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        return EvalVerdict(job_id="", op=op, error=f"submit failed: {type(e).__name__}: {e}")

    job_id = resp.get("job_id", "")
    if not job_id:
        return EvalVerdict(job_id="", op=op, error=f"submit returned no job_id: {resp}")

    deadline = time.time() + timeout
    while True:
        try:
            status = _http_get(f"{base}/api/v1/jobs/{job_id}")
        except (urllib.error.URLError, OSError) as e:
            return EvalVerdict(job_id=job_id, op=op, error=f"poll failed: {type(e).__name__}: {e}")
        st = status.get("status")
        if st in ("done", "failed"):
            break
        if time.time() > deadline:
            return EvalVerdict(job_id=job_id, op=op, error=f"poll timeout after {timeout}s")
        time.sleep(poll_interval)

    try:
        envelope = _http_get(f"{base}/api/v1/jobs/{job_id}/result")
    except (urllib.error.URLError, OSError) as e:
        return EvalVerdict(job_id=job_id, op=op, error=f"fetch result failed: {type(e).__name__}: {e}")

    # /api/v1/jobs/<id>/result 返回顶层是 {job, result}, ops 在 result.ops; 也兼容直接 {ops}
    result = envelope.get("result", envelope) if isinstance(envelope, dict) else {}
    ops = result.get("ops", []) or []
    op_result = ops[0] if ops else {}
    _raw = op_result.get("raw") or {}
    _score = op_result.get("score")
    if _score is None and isinstance(_raw, dict):
        _score = _raw.get("score")
    return EvalVerdict(
        job_id=job_id,
        op=op,
        verdict=op_result.get("verdict", "unknown"),
        case_pass=op_result.get("case_pass", 0),
        case_total=op_result.get("case_total", 0),
        score=_score,
        summary=_summarize_op_result(op_result),
        raw=op_result,
    )


async def submit_and_wait(
    base_url: str,
    op: str,
    txt_content: str,
    *,
    alias: str,
    device_id: int,
    poll_interval: float = 5.0,
    timeout: float = 600.0,
) -> EvalVerdict:
    """Async wrapper. 用 asyncio.to_thread 跑同步实现, 避免阻塞 SDK event loop."""
    return await asyncio.to_thread(
        submit_and_wait_sync,
        base_url, op, txt_content,
        alias=alias, device_id=device_id,
        poll_interval=poll_interval, timeout=timeout,
    )
