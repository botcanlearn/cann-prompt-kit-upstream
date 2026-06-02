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


def _case_sol_score(c: dict):
    """单 case 的 SOL-Score (Speed-Of-Light), 与 cann-bench per_case_sol_score 同公式。

    cann-bench 不把 SOL 写进 case dict (case 只存 baseline_perf_us / elapsed_us /
    t_hw_us 三个锚点), 前端那张表的 "SOL x.xx" 也是现算的。这里复刻同一公式:
        denom = (T_cand - T_HW) + (T_baseline - T_HW)
        sol   = (T_baseline - T_HW) / denom
    含 cann-bench 的 fallback: baseline 缺失时取 max(T_HW*3, 10)。
    语义: 0.5≈与基线同速, 1.0≈打到理论硬件下界, >1.0 突破下界, →0 远慢于基线。
    取不到锚点 / 分母≤0 返回 None。纯展示用, 不参与评分。
    """
    tb = c.get("baseline_perf_us")
    tc = c.get("elapsed_us")
    th = c.get("t_hw_us")
    if not all(isinstance(x, (int, float)) for x in (tb, tc, th)):
        return None
    if tc <= 0 or th <= 0:
        return None
    if tb <= 0:
        tb = max(th * 3.0, 10.0)  # 与 cann-bench _fallback_baseline_from_hw 一致
    denom = (tc - th) + (tb - th)
    if denom <= 0:
        return None
    return (tb - th) / denom


def _format_passed_perf(op_result: dict, max_cases: int = 20) -> str:
    """通过 (status==success) case 的性能摘要, 回给 agent 看。

    背景: _format_verdict_text 只回总通过数 + 总 score, 失败 case 才回错误明细;
    达标 case 的性能 (跑多快、离硬件下界多远) 模型完全看不到。但综合分里性能占一半
    (wp=0.5), 模型想优化性能却没有性能反馈。这里把达标 case 的性能补回去。

    每个 success case 带: elapsed_us 实测耗时, speedup 相对 baseline 加速比,
    SOL-Score (现算, 见 _case_sol_score)。纯反馈增强, 不动 cann-bench 评分机制。
    任何异常都吞掉返回 ""。
    """
    try:
        raw = op_result.get("raw") or {}
        if not isinstance(raw, dict):
            return ""
        cases = raw.get("cases") or []
        passed = [c for c in cases
                  if isinstance(c, dict) and c.get("status") == "success"]
        if not passed:
            return ""

        def _num(c, k):
            v = c.get(k)
            return v if isinstance(v, (int, float)) else None

        sol_of = {id(c): _case_sol_score(c) for c in passed}

        lines: list[str] = []
        sols = [s for s in sol_of.values() if s is not None]
        if sols:
            avg = sum(sols) / len(sols)
            lines.append(
                f"通过 case 性能 (SOL-Score: 0.5≈基线速度, 1.0≈理论硬件下界, >1 突破下界): "
                f"均 {avg:.2f}, 最低 {min(sols):.2f}, 最高 {max(sols):.2f} "
                f"(共 {len(passed)} 个通过 case)")

        # 逐 case 列, 按 SOL 升序 (先列最慢/最该优化的); SOL 缺失的排最后。
        def _sortkey(c):
            s = sol_of[id(c)]
            return s if s is not None else float("inf")

        rows: list[str] = []
        for c in sorted(passed, key=_sortkey)[:max_cases]:
            seg = f"case[{c.get('case_id', '?')}]"
            us = _num(c, "elapsed_us")
            sp = _num(c, "speedup")
            sol = sol_of[id(c)]
            if us is not None:
                seg += f" {us:.1f}µs"
            if sp is not None:
                seg += f" {sp:.2f}×"
            if sol is not None:
                seg += f" SOL {sol:.2f}"
            rows.append(seg)
        if len(passed) > max_cases:
            rows.append(f"... (+{len(passed) - max_cases} more passed cases)")
        if rows:
            lines.append("; ".join(rows))
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001 - 性能摘要异常不该 break try_kernel
        return f"(perf summary error: {type(e).__name__}: {e})"


def _summarize_op_result(op_result: dict) -> str:
    """从 result.ops[0] 提取一句给模型看的关键摘要.

    cann-eval-web 给每个 op 已经聚合了 first_error / summary 字段, 优先用. 兜底
    扫 raw.cases 找第一个 status=='failed' 的 error_msg (cann_bench backend 形态).
    用 try/except 包整段, 任何异常都不该 break try_kernel 工具.

    verdict / cases / score 已由 _format_verdict_text 单独展示, 这里给:
      - 全过: 通过 case 的性能 (引导继续优化 perf, perf 占综合分一半)
      - 失败/部分通过: 错误细节 + 已通过 case 的性能 (让模型知道哪些已达标、多快)
    """
    parts: list[str] = []
    try:
        verdict = op_result.get("verdict", "unknown")
        perf = _format_passed_perf(op_result)  # 达标 case 的性能, 两种情况都想让模型看到

        if verdict == "passed":
            # 全过: 没有错误细节, 回性能摘要 (旧行为返回空 -> 模型看不到性能)
            return perf

        # 失败/部分通过: 先错误细节 (优先 eval-web 抓好的完整 error_context, 没有再退回
        # first_error / summary, 最后兜底扫 raw.cases), 再附已通过 case 的性能。
        err_ctx = op_result.get("error_context")
        if err_ctx:
            parts.append("error_context:\n" + err_ctx)
        else:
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

        if perf:
            parts.append("passed_cases_perf:\n" + perf)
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


# ---------------- debug (旁路诊断, 复用已评测 job 的源码) ---------------- #

@dataclass
class DebugResult:
    debug_id: str
    op: str
    mode: str
    verdict: str = "unknown"          # hang / crash / memory_error / clean / inconclusive
    summary: str = ""
    findings: list = field(default_factory=list)
    raw_log_url: str = ""
    error: str | None = None          # client side error (网络 / 解析)


def _summarize_debug_result(result: dict) -> str:
    """把 debug_result.json 压成一句给模型看的病因摘要 (含 findings hint)。"""
    parts: list[str] = []
    try:
        verdict = result.get("verdict", "unknown")
        summary = result.get("summary", "")
        parts.append(f"verdict={verdict}" + (f": {summary}" if summary else ""))
        for f in (result.get("findings") or [])[:6]:
            if not isinstance(f, dict):
                continue
            parts.append(f"- [{f.get('type', '?')}] {f.get('hint', '')}".rstrip())
            # 把全部 evidence 行 (含 backtrace #0 file:line 这类定位帧) 都带上,
            # 不能只取 ev[0] —— memcheck/coredump 的崩溃位置常在第 2+ 行。
            ev = f.get("evidence")
            ev_lines = ev if isinstance(ev, list) else ([ev] if ev else [])
            for e in ev_lines[:5]:
                parts.append(f"    {str(e)[:200]}")
        # error 上下文 (服务端以 "error" 为锚取上下各 10 行拼接); debug 诊断的主体信息
        ec = result.get("error_context")
        if ec:
            parts.append("\n相关日志 (error 命中行 ±10):\n" + str(ec))
    except Exception as e:  # noqa: BLE001 — 摘要异常不该 break debug_kernel
        parts.append(f"(debug summary error: {type(e).__name__}: {e})")
    return "\n".join(parts) or "(no debug detail)"


def debug_and_wait_sync(
    base_url: str,
    op: str,
    *,
    mode: str,
    job_id: str,
    device_id: int,
    poll_interval: float = 5.0,
    timeout: float = 1800.0,
) -> DebugResult:
    """对 job_id 已评测的源码触发 mode 调试, 轮询到完成。给 async wrapper 用。"""
    base = base_url.rstrip("/")
    try:
        resp = _http_post_multipart(
            f"{base}/api/v1/debug",
            fields={"mode": mode, "device_id": str(device_id), "job_id": job_id},
            files={},
        )
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        return DebugResult(debug_id="", op=op, mode=mode,
                           error=f"debug submit failed: {type(e).__name__}: {e}")

    debug_id = resp.get("debug_id", "")
    if not debug_id:
        return DebugResult(debug_id="", op=op, mode=mode,
                           error=f"debug submit returned no debug_id: {resp}")

    deadline = time.time() + timeout
    while True:
        try:
            status = _http_get(f"{base}/api/v1/debug/{debug_id}")
        except (urllib.error.URLError, OSError) as e:
            return DebugResult(debug_id=debug_id, op=op, mode=mode,
                               error=f"debug poll failed: {type(e).__name__}: {e}")
        if status.get("status") in ("done", "failed"):
            break
        if time.time() > deadline:
            return DebugResult(debug_id=debug_id, op=op, mode=mode,
                               error=f"debug poll timeout after {timeout}s")
        time.sleep(poll_interval)

    try:
        envelope = _http_get(f"{base}/api/v1/debug/{debug_id}/result")
    except (urllib.error.URLError, OSError) as e:
        return DebugResult(debug_id=debug_id, op=op, mode=mode,
                           error=f"fetch debug result failed: {type(e).__name__}: {e}")

    result = envelope.get("result", envelope) if isinstance(envelope, dict) else {}
    return DebugResult(
        debug_id=debug_id,
        op=op,
        mode=result.get("mode", mode),
        verdict=result.get("verdict", "unknown"),
        summary=_summarize_debug_result(result),
        findings=result.get("findings", []) or [],
        raw_log_url=result.get("raw_log_url", ""),
    )


async def debug_and_wait(
    base_url: str,
    op: str,
    *,
    mode: str,
    job_id: str,
    device_id: int,
    poll_interval: float = 5.0,
    timeout: float = 1800.0,
) -> DebugResult:
    """Async wrapper, 用 asyncio.to_thread 跑同步实现。"""
    return await asyncio.to_thread(
        debug_and_wait_sync,
        base_url, op,
        mode=mode, job_id=job_id, device_id=device_id,
        poll_interval=poll_interval, timeout=timeout,
    )
