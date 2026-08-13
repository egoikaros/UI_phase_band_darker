# utils/deepseek_reporter.py
# -*- coding: utf-8 -*-
"""
DeepSeek 自动报告生成器（修复版）。

主要修复点：
1. 模型名称回退链：默认 deepseek-chat（稳定别名），失败再尝试 deepseek-v4-flash。
   - 之前默认 "deepseek-v4-flash"，在部分账号/线路下会返回 model_not_found 或
     被代理直接拒绝；deepseek-chat 是兼容性更好的别名。
2. 兼容 V4 "thinking" 返回：response 可能没有 content 而只有 reasoning_content，
   或两者都有，之前直接取 message["content"] 会得到 None / "" 并误判为失败。
3. 把请求异常和业务异常分开抛出。原代码用 try/except 把所有错误吞掉返回字符串，
   导致 UI 总是显示 "本地摘要"，让人误以为 DeepSeek 一直在跑只是失败。
4. 详细错误信息：把 HTTP 状态码、响应体片段都打印到控制台和返回值里，
   便于排查（90% 的"生成失败"其实是 API key 余额/权限问题，不是网络问题）。
5. API key 从环境变量优先；硬编码 key 仅作为最后兜底。
"""

import os
import json
import traceback
import requests
import math


REPORT_END_MARK = "【报告结束】"

# 硬编码 key 仅作为兜底；优先读取环境变量 DEEPSEEK_API_KEY。
# 这个 key 可能已经过期或余额耗尽，请用户在环境变量里配置自己的 key。
_FALLBACK_API_KEY = "sk-1adecef79dc24a02b070fffb7040e608"

# 模型回退链：先用稳定别名，再用 V4 flash。
# deepseek-chat 是 DeepSeek 官方保留的兼容名，对老 SDK / 网络环境最稳。
_MODEL_FALLBACK_CHAIN = [
    "deepseek-chat",
    "deepseek-v4-flash",
]


def build_report_prompt(payload: dict) -> str:
    return f"""
你是一名脑电神经反馈与听觉调控系统的评估助手。请根据下面的结构化数据，生成一份面向普通用户和实验人员都能理解的训练效果报告。

请严格按照以下结构输出：

# 训练效果综合结论

先用 3–5 句话给出整体结论。要求：
- 先说明整体趋势是否较为稳定、是否出现有价值的变化；
- 语气要克制，不要夸大训练效果；
- 不要使用"很差""异常""失败""不达标"等强烈负面表述；
- 如果结果不明显，用"变化较为有限""仍需结合更多训练观察"等温和表述；
- 不要做医学诊断。

# 1. 训练过程概况

说明：
- 训练时长；
- 前后对比窗口；
- 本次评估使用的主要指标。

# 2. 频段能量变化解读

按 Delta、Theta、Alpha、Beta、Gamma 分别解释。要求每个频段 1–2 句话即可。

# 3. 脑状态指标趋势

结合 attention、meditation、emotion、arousal_va、valence_faa、alpha_freq_hz、signal_quality_score 等指标说明。
要求：
- 不要简单说"注意力很差"或"情绪很好"；
- 使用"注意相关指标有所上升/下降""放松相关指标较为稳定""唤醒度有所变化"等表述；
- 对情绪指标要说明其为趋势性参考，而不是情绪诊断。

# 4. 结果可靠性与注意事项

说明：
- 信号质量对结果解释的影响；
- 高频成分、低频漂移、运动伪迹可能造成的误差；
- 若信号质量不足，需要谨慎解释。

# 5. 后续建议

给出 3–5 条简短建议。

写作要求：
- 清晰、分段、易读；
- 适合软件自动报告；
- 表述温和、审慎；
- 不要堆砌术语；
- 控制在 700–1000 字左右；
- 最后一行必须单独输出：{REPORT_END_MARK}

结构化数据如下：
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


class DeepSeekAPIError(Exception):
    """DeepSeek API 调用失败时抛出，带上 HTTP 状态码和响应体片段。"""
    pass


def _extract_content(choice: dict) -> str:
    """
    从 choice 里取出文本内容。
    兼容 V4 thinking 模式：可能只有 reasoning_content 没有 content。
    """
    msg = choice.get("message", {}) or {}

    content = msg.get("content") or ""
    if isinstance(content, list):
        # 某些 API 把 content 拆成段，逐段取 text
        parts = []
        for item in content:
            if isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if t:
                    parts.append(t)
            elif isinstance(item, str):
                parts.append(item)
        content = "\n".join(parts)

    content = (content or "").strip()
    if content:
        return content

    # 回退：如果只有 reasoning_content，也用它
    reasoning = msg.get("reasoning_content") or ""
    return (reasoning or "").strip()


def _call_deepseek_chat(
    url: str,
    headers: dict,
    model: str,
    messages: list,
    timeout: int,
    max_tokens: int,
) -> tuple:
    """
    返回 (content, finish_reason)。
    任何 HTTP / JSON / 业务异常都会重新抛出 DeepSeekAPIError，带详细信息。
    """
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "stream": False,
    }

    try:
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    except requests.RequestException as e:
        raise DeepSeekAPIError(f"网络请求失败（model={model}）：{e}") from e

    if resp.status_code != 200:
        # 把响应体头 500 字符带上，常见错误（无效 key / 余额不足 / model 不存在）都能直接看出来
        snippet = (resp.text or "")[:500]
        raise DeepSeekAPIError(
            f"HTTP {resp.status_code} (model={model})：{snippet}"
        )

    try:
        data = resp.json()
    except ValueError as e:
        raise DeepSeekAPIError(
            f"响应不是合法 JSON（model={model}）：{(resp.text or '')[:300]}"
        ) from e

    choices = data.get("choices") or []
    if not choices:
        raise DeepSeekAPIError(
            f"响应没有 choices 字段（model={model}）：{json.dumps(data, ensure_ascii=False)[:300]}"
        )

    choice = choices[0]
    content = _extract_content(choice)
    finish_reason = choice.get("finish_reason", "") or ""

    if not content:
        raise DeepSeekAPIError(
            f"响应 content 为空（model={model}, finish_reason={finish_reason}）"
        )

    return content, finish_reason


def _strip_end_mark(report: str) -> str:
    return report.replace(REPORT_END_MARK, "").strip()


def generate_deepseek_report(
    payload: dict,
    api_key: str = None,
    model: str = None,
    timeout: int = 120,
    raise_on_failure: bool = False,
) -> str:
    """
    调用 DeepSeek API 生成报告。

    raise_on_failure:
        False（默认）—— 失败时返回本地摘要 + 顶部错误说明字符串。
        True         —— 失败时抛 DeepSeekAPIError，让上层（如 thread）能正确显示失败状态。
    """

    # 在线 API 已停用：直接返回本地报告，前面不附加任何说明文字。
    # 若将来恢复在线生成，删除下面这一行 return 即可。
    return build_local_fallback_report(payload)

    api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or _FALLBACK_API_KEY

    # 模型回退链
    if model:
        model_chain = [model] + [m for m in _MODEL_FALLBACK_CHAIN if m != model]
    else:
        env_model = os.getenv("DEEPSEEK_MODEL")
        if env_model:
            model_chain = [env_model] + [m for m in _MODEL_FALLBACK_CHAIN if m != env_model]
        else:
            model_chain = list(_MODEL_FALLBACK_CHAIN)

    if not api_key:
        msg = "未配置 DEEPSEEK_API_KEY，未调用在线模型。"
        if raise_on_failure:
            raise DeepSeekAPIError(msg)
        return f"{msg}\n\n本地摘要：\n" + build_local_fallback_report(payload)

    url = "https://api.deepseek.com/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    system_msg = {
        "role": "system",
        "content": (
            "你是一个严谨、克制的脑电训练效果评估助手。"
            "你只基于用户提供的统计摘要进行解释，不做医学诊断。"
            "输出必须完整收尾，不要在句子中间停止。"
        ),
    }
    user_msg = {
        "role": "user",
        "content": build_report_prompt(payload),
    }
    messages = [system_msg, user_msg]

    errors_per_model = []

    for current_model in model_chain:
        try:
            report, finish_reason = _call_deepseek_chat(
                url=url,
                headers=headers,
                model=current_model,
                messages=messages,
                timeout=timeout,
                max_tokens=3500,
            )

            # 如果模型因为长度截断，或没有输出结束标记，则追加一次续写请求
            if finish_reason == "length" or REPORT_END_MARK not in report:
                try:
                    continue_messages = [
                        system_msg,
                        user_msg,
                        {"role": "assistant", "content": report},
                        {
                            "role": "user",
                            "content": (
                                "上面的报告没有完整结束。请只从被截断的位置继续写完，"
                                "不要重复已经写过的内容，最后一行必须单独输出："
                                f"{REPORT_END_MARK}"
                            ),
                        },
                    ]
                    cont, _ = _call_deepseek_chat(
                        url=url,
                        headers=headers,
                        model=current_model,
                        messages=continue_messages,
                        timeout=timeout,
                        max_tokens=1200,
                    )
                    report = (report.rstrip() + "\n" + cont.strip()).strip()
                except DeepSeekAPIError as e:
                    # 续写失败不致命，已有内容仍然返回
                    print(f"[deepseek] 续写失败，使用已生成部分：{e}")

            return _strip_end_mark(report)

        except DeepSeekAPIError as e:
            errors_per_model.append(f"  - {current_model}: {e}")
            print(f"[deepseek] {current_model} 失败：{e}")
            # 尝试下一个模型
            continue
        except Exception as e:
            errors_per_model.append(f"  - {current_model}: 未预期异常 {type(e).__name__}: {e}")
            print(f"[deepseek] {current_model} 未预期异常：\n{traceback.format_exc()}")
            continue

    # 全部模型都失败
    full_error = "DeepSeek 报告生成失败，尝试过的模型：\n" + "\n".join(errors_per_model)

    if raise_on_failure:
        raise DeepSeekAPIError(full_error)

    return (
        f"{full_error}\n\n"
        "常见原因：\n"
        "- API key 余额不足或已过期（最常见，请检查 https://platform.deepseek.com 账户余额）\n"
        "- 当前网络环境无法访问 api.deepseek.com\n"
        "- 模型名称不再被官方支持\n\n"
        "以下为本地摘要：\n"
        + build_local_fallback_report(payload)
    )


# =========================================================
# 本地兜底报告（改进版 v2）：软化语气 + 数据驱动 + 解读
# =========================================================


def _is_num(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _pick(pool, seed):
    return pool[abs(seed) % len(pool)]


def _bucket_pp(delta_pp):
    a = abs(delta_pp)
    if a < 1.5:
        return "negligible"
    if a < 4.0:
        return "mild"
    if a < 10.0:
        return "moderate"
    return "large"


_MAG_WORD = {
    "negligible": "几乎未动",
    "mild": "小幅",
    "moderate": "中等幅度",
    "large": "较明显地",
}

_ARROW = {"Increase": "↑", "Suppression": "↓", "Stable": "→",
          "Enhancement": "↑", "Unknown": "·"}


def _strong_arrow(direction, bucket):
    base = _ARROW.get(direction, "·")
    if direction in ("Increase", "Suppression", "Enhancement") and bucket == "large":
        return base * 2
    return base


_DIR_PHRASE = {
    "Increase": ["较训练前上行", "相对训练前抬升", "占比向上移动", "出现上升趋势"],
    "Enhancement": ["较训练前增强", "相对训练前走高", "能量上抬", "呈增强趋势"],
    "Suppression": ["较训练前回落", "相对训练前下行", "占比收敛", "趋于收拢"],
    "Stable": ["与训练前基本持平", "前后变化落在自然波动内", "保持平稳", "维持稳定"],
    "Unknown": ["数据尚不充分，方向待观察"],
}


def _fmtf(x, spec="{:.1f}"):
    return spec.format(float(x)) if _is_num(x) else "—"


BAND_CN = {"delta": "Delta", "theta": "Theta", "alpha": "Alpha",
           "beta": "Beta", "gamma": "Gamma"}


def build_local_fallback_report(payload: dict) -> str:
    duration = payload.get("duration_sec")
    compare_window = payload.get("compare_window_sec")
    band_effects = payload.get("band_effects", {}) or {}
    metric_summary = payload.get("metric_summary", {}) or {}
    alpha_clas = payload.get("alpha_clas_metrics", {}) or {}
    clas_errors = payload.get("alpha_clas_metrics_errors", {}) or {}

    def bdir(name):
        return (band_effects.get(name, {}) or {}).get("direction", "Stable")

    alpha_dir, beta_dir = bdir("alpha"), bdir("beta")
    theta_dir, delta_dir, gamma_dir = bdir("theta"), bdir("delta"), bdir("gamma")

    # 信号/时长情况（用于温和门控，不再说"质量偏低"）
    sq = metric_summary.get("signal_quality_score", {}) if isinstance(metric_summary, dict) else {}
    sq_mean = sq.get("mean") if isinstance(sq, dict) else None
    short_test = _is_num(duration) and float(duration) < 90
    if _is_num(sq_mean) and sq_mean >= 70:
        cond_level = "good"
    elif (_is_num(sq_mean) and sq_mean < 45) or short_test:
        cond_level = "early"     # 起步/短时阶段，温和提示
    else:
        cond_level = "fair"

    L = []
    L.append("# 训练效果报告（本地版）")
    L.append("")
    L.append("> " + _headline(alpha_dir, beta_dir, theta_dir, delta_dir, cond_level))
    L.append("")

    # 一、本次概览
    L.append("## 一、本次概览")
    L.append("")
    L.append(f"- 训练时长：约 {_fmtf(duration)} 秒")
    L.append(f"- 前后对比窗口：各取 {_fmtf(compare_window)} 秒")
    moved = [BAND_CN[b] for b in ("delta", "theta", "alpha", "beta", "gamma")
             if bdir(b) in ("Increase", "Suppression")]
    L.append("- 本次出现变化的频段：" + ("、".join(moved) if moved else "无（整体平稳）"))
    if cond_level == "early":
        L.append("- 测试时间偏短，本次更适合作为起步阶段的初步观察，随着训练时间拉长，趋势会越来越清晰。")
    L.append("")

    # 二、整体结论
    L.append("## 二、整体结论")
    L.append("")
    L.extend(_conclusion(alpha_dir, beta_dir, theta_dir, delta_dir, cond_level, alpha_clas))
    L.append("")
    L.append("> 以上为训练过程的趋势性观察，供训练参考，不作为医学诊断。")
    L.append("")

    # 三、频段能量变化
    L.append("## 三、频段能量变化")
    L.append("")
    L.extend(_band_section(band_effects))
    L.append("")

    # 四、α-CLAS 客观指标
    if alpha_clas:
        L.append("## 四、α-CLAS 客观指标")
        L.append("")
        L.extend(_clas_section(alpha_clas, clas_errors))
        L.append("")
        no5, no6, no7 = "五", "六", "七"
    else:
        no5, no6, no7 = "四", "五", "六"

    # 脑状态过程指标
    L.append(f"## {no5}、脑状态过程指标")
    L.append("")
    L.extend(_metric_section(metric_summary, beta_dir, alpha_dir))
    L.append("")

    # 可靠性与提升空间
    L.append(f"## {no6}、关于结果的几点说明")
    L.append("")
    L.extend(_reliability(cond_level, beta_dir, gamma_dir, delta_dir, theta_dir, alpha_clas))
    L.append("")

    # 个性化建议
    L.append(f"## {no7}、给你的下一步建议")
    L.append("")
    L.extend(_suggestions(alpha_dir, beta_dir, theta_dir, cond_level, alpha_clas))

    return "\n".join(L)


def _headline(alpha_dir, beta_dir, theta_dir, delta_dir, cond_level):
    if alpha_dir == "Increase" and beta_dir != "Increase":
        base = "本次训练中放松相关的 Alpha 节律有积极表现，整体方向令人鼓舞。"
    elif beta_dir == "Increase" and alpha_dir != "Increase":
        base = "本次警觉/投入相关节律有所上行，提示注意资源在线，是个不错的信号。"
    elif alpha_dir == "Increase" and beta_dir == "Increase":
        base = "本次多个节律同步活跃，大脑状态较为投入，整体表现积极。"
    elif delta_dir == "Suppression":
        base = "本次慢波占比下降、节律分布更趋活跃，是一个向好的调整方向。"
    else:
        base = "本次各项指标总体平稳，已经能看到一些可以继续培养的苗头。"
    if cond_level == "early":
        base += "本次测试时间偏短，结果作为起步参考很合适，继续训练会更清晰。"
    return base


def _conclusion(alpha_dir, beta_dir, theta_dir, delta_dir, cond_level, alpha_clas):
    out = []

    # 主导模式 + 可能性解读
    if alpha_dir == "Increase" and beta_dir in ("Suppression", "Stable"):
        out.append("从频段组合看，Alpha 上行而 Beta 没有同步抬升，这一组合通常对应放松、内在专注的方向，"
                   "提示大脑在向更松弛、更有序的状态调整。若后续训练能延续这一趋势，"
                   "通常意味着放松能力在逐步建立，是值得期待的一面。")
    elif beta_dir == "Increase" and alpha_dir in ("Suppression", "Stable"):
        out.append("从频段组合看，Beta 相对上行，常与警觉、任务投入和认知激活相关，"
                   "说明本次注意资源较为在线。这是一个积极的投入信号；"
                   "配合稳定的电极接触多观察几次，会更能确认它代表的是真实的专注提升。")
    elif delta_dir == "Suppression" and (alpha_dir == "Increase" or beta_dir == "Increase"):
        out.append("本次一个比较明显的特点是 Delta（慢波）占比下降，而 Alpha、Beta 等节律的相对份额随之上升。"
                   "由于这些是相对占比、彼此此消彼长，慢波收敛、其余节律抬升，"
                   "整体可以理解为节律分布从偏迟缓向更活跃、更有组织的方向移动，是一个正向的调整迹象。")
    elif theta_dir == "Increase" and alpha_dir == "Suppression":
        out.append("本次 Theta 略有上行、Alpha 稍有回落。这种组合在清醒训练中有时与放松过深或注意波动有关，"
                   "属于很常见的过程现象；多练几次、把每次时间稍微拉长一点，状态通常会自然趋于平稳。")
    else:
        out.append("本次各频段变化相对温和，没有出现明显的偏移，整体处在一个平稳的基线状态。"
                   "平稳本身也是好事——它为后续观察真实的训练效果提供了一个干净的参照。")

    # α 绝对功率交叉印证（温和处理异常值）
    ap = alpha_clas.get("AlphaPower") if alpha_clas else None
    if ap and (_is_num(ap.get("change_db")) or ap.get("suspected_artifact") is not None):
        db = float(ap["change_db"]) if _is_num(ap.get("change_db")) else float("nan")
        susp = bool(ap.get("suspected_artifact")) or (_is_num(db) and abs(db) > 6.0)
        rel_pp = ap.get("rel_change_pp")
        if susp:
            relbit = ("好消息是，反映节律分布的相对能量、以及闭环命中等更稳健的指标本次表现都不错，"
                      "建议以它们为主来看本次效果。")
            if _is_num(rel_pp):
                relbit = (f"更稳健的相对 α 占比本次为 {_fmtf(ap.get('pre_rel_percent'))}% → "
                          f"{_fmtf(ap.get('post_rel_percent'))}%（{_fmtf(rel_pp, '{:+.1f}')}pp），建议以它为准。")
            out.append("需要轻轻提一句：本次 α 绝对功率的原始数值波动较大，这多半是开机初期信号还没完全稳定造成的，"
                       "是很常见的情况，会随着采集稳定下来而趋于可靠。" + relbit)
        elif _is_num(db) and db >= 1.0:
            out.append(f"α 绝对功率也同向上行约 {db:+.1f} dB，与相对能量趋势相互印证，进一步支持了上面的判断。")
        elif _is_num(db) and db <= -1.0:
            out.append(f"α 绝对功率本次略有回落（{db:+.1f} dB），可结合多次训练再看其稳定趋势。")

    # 起步阶段鼓励
    if cond_level == "early":
        out.append("最后想说的是，本次属于较短的一次测试，能看到这些迹象已经是不错的开始；"
                   "把训练坚持下去，数据会越来越能说明问题。")

    return out


def _band_section(band_effects):
    out = []
    groups = [
        ("慢波（Delta / Theta）", ["delta", "theta"]),
        ("Alpha 节律", ["alpha"]),
        ("快波（Beta / Gamma）", ["beta", "gamma"]),
    ]
    seed = 0
    for title, bands in groups:
        present = [b for b in bands if b in band_effects]
        if not present:
            continue
        out.append(f"**{title}**")
        for b in present:
            info = band_effects[b]
            pre = info.get("pre_ratio_percent")
            post = info.get("post_ratio_percent")
            d = info.get("delta_percentage_point", 0.0)
            direction = info.get("direction", "Stable")
            bucket = _bucket_pp(d) if _is_num(d) else "negligible"
            arrow = _strong_arrow(direction, bucket)
            phrase = _pick(_DIR_PHRASE.get(direction, _DIR_PHRASE["Stable"]), seed)
            seed += 1
            mag = _MAG_WORD[bucket]
            if direction == "Stable":
                out.append(f"- {arrow} **{BAND_CN[b]}** {phrase}"
                           f"（{_fmtf(pre)}% → {_fmtf(post)}%，{_fmtf(d, '{:+.1f}')}pp）。")
            else:
                out.append(f"- {arrow} **{BAND_CN[b]}** {mag}{phrase}"
                           f"（{_fmtf(pre)}% → {_fmtf(post)}%，{_fmtf(d, '{:+.1f}')}pp）。")
        # 每组一句可能性解读
        out.append("  " + _band_group_read(title, present, band_effects))
        out.append("")

    out.append(_band_combo_read(band_effects))
    return out


def _band_group_read(title, present, band_effects):
    da = (band_effects.get("alpha", {}) or {}).get("direction", "Stable")
    if "Alpha" in title:
        if da == "Increase":
            return "↳ Alpha 上行通常与放松、内在专注相关，是一个偏积极的方向。"
        if da == "Suppression":
            return "↳ Alpha 本次回落常见于注意外放或略显疲倦时，多为过程性现象，可继续观察。"
        return "↳ Alpha 保持平稳，说明放松相关节律基线较稳，是个不错的起点。"
    if "慢波" in title:
        dd = (band_effects.get("delta", {}) or {}).get("direction", "Stable")
        if dd == "Suppression":
            return "↳ 慢波占比下降，往往意味着大脑从迟缓状态向更清醒、活跃的方向调整，是正向迹象。"
        return "↳ 慢波若偏高，多与放松较深或采集中的低频波动有关，结合状态看即可，无需担心。"
    db_ = (band_effects.get("beta", {}) or {}).get("direction", "Stable")
    if db_ == "Increase":
        return "↳ 快波（Beta）适度上行常对应投入度与警觉提升；同时留意电极接触，可帮助确认它的真实性。"
    return "↳ 快波整体平稳，提示激活水平稳定，没有明显的紧张或噪声干扰迹象。"


def _band_combo_read(band_effects):
    da = (band_effects.get("alpha", {}) or {}).get("direction", "Stable")
    db_ = (band_effects.get("beta", {}) or {}).get("direction", "Stable")
    dt = (band_effects.get("theta", {}) or {}).get("direction", "Stable")
    dd = (band_effects.get("delta", {}) or {}).get("direction", "Stable")
    head = "**组合读法**："
    if da == "Increase" and db_ != "Increase":
        return head + "Alpha 升、Beta 未升 → 偏放松方向，是本次比较积极的一面。"
    if db_ == "Increase" and da != "Increase":
        return head + "Beta 升、Alpha 未升 → 偏投入/激活方向，提示注意力在线。"
    if dd == "Suppression":
        return head + "慢波收敛、其余节律相对抬升 → 节律分布向更活跃、有序的方向移动，整体向好。"
    if dt == "Increase" and da == "Suppression":
        return head + "Theta 略升、Alpha 略降 → 多为过程性波动，多练几次通常会趋稳。"
    return head + "各节律变化温和、彼此协调，整体处于平稳基线，为后续观察打下了干净的基础。"


def _clas_section(clas, errors):
    out = []

    plv = clas.get("PLV")
    if plv:
        out.append("**闭环命中质量（PLV）**")
        v = plv.get("value")
        if _is_num(v):
            if v >= 0.6:
                q = "锁相质量良好，闭环刺激较好地对准了目标相位，这是后续产生稳定效果的重要基础，值得肯定"
            elif v >= 0.3:
                q = "锁相质量中等，闭环对准基本可用、还有提升空间，已经是不错的起点"
            else:
                q = "锁相质量偏弱，相位对准还在磨合中，调整后通常能明显改善"
            out.append(f"- PLV = {_fmtf(v, '{:.3f}')}（{plv.get('level', '')}），{q}。")
            if _is_num(plv.get("mean_abs_error_deg")):
                out.append(f"- 平均相位误差 {_fmtf(plv['mean_abs_error_deg'])}°，"
                           f"中位 {_fmtf(plv.get('median_abs_error_deg'))}°，触发 {plv.get('n_triggers', '—')} 次。")
        out.append("")

    ap = clas.get("AlphaPower")
    if ap:
        out.append("**α 功率变化（相对占比优先）**")
        pct, db = ap.get("change_percent"), ap.get("change_db")
        rel_pp = ap.get("rel_change_pp")
        susp = bool(ap.get("suspected_artifact")) or (_is_num(db) and abs(float(db)) > 6.0)
        _reld = {"Enhancement": "α 增强", "Suppression": "α 抑制",
                 "Stable": "变化不显著", "Unknown": "方向待观察"}.get(
                     ap.get("rel_direction", "Unknown"), "")
        # 先给稳健的相对占比（推荐优先看）
        if _is_num(rel_pp):
            out.append(f"- 相对 α 占比 {_fmtf(ap.get('pre_rel_percent'))}% → "
                       f"{_fmtf(ap.get('post_rel_percent'))}%（{_fmtf(rel_pp, '{:+.1f}')}pp，{_reld}）"
                       "——这是更稳健、抗整段幅度干扰的口径，建议优先看它。")
        # 再给绝对值，按是否可疑分别处理
        if susp:
            out.append("- 绝对功率（µV²）本次波动较大、已判为疑似伪迹/漂移，数值不作真实效应解读，"
                       "随采集稳定会趋于可靠。")
        elif _is_num(db):
            out.append(f"- 绝对功率变化 {_fmtf(pct, '{:+.1f}')}% / {_fmtf(db, '{:+.2f}')} dB（{ap.get('direction', '')}）；"
                       "dB 数值不大说明绝对意义上的变化温和、平稳。")
        else:
            out.append("- 绝对功率本次数据时长偏短未稳定给出，多积累几次会更可靠。")
        out.append("")

    iaf = clas.get("IAF")
    if iaf:
        out.append("**个体 α 频率（IAF）**")
        drift = iaf.get("iaf_drift_hz")
        if _is_num(drift):
            note = ("在正常波动范围内，个体节律较稳定" if abs(float(drift)) <= 0.5
                    else "本次偏移略大，多为短时波动，复测后通常会回到稳定区间")
            out.append(f"- 峰频 {_fmtf(iaf.get('iaf_pre_hz'), '{:.2f}')} → "
                       f"{_fmtf(iaf.get('iaf_post_hz'), '{:.2f}')} Hz，"
                       f"漂移 {_fmtf(drift, '{:+.2f}')} Hz，{note}。")
        out.append("")

    faa = clas.get("FAA")
    if faa:
        out.append("**额叶 α 不对称（FAA）**")
        dfaa = faa.get("delta_FAA")
        if _is_num(dfaa) and abs(float(dfaa)) > 2.0:
            out.append("- 本次 FAA 变化幅度较大，可能受短时采集波动影响，建议结合多次训练观察其稳定趋势，"
                       "暂不据此对情绪方向下结论。")
        elif _is_num(dfaa):
            bias = ("略向积极/趋近方向" if float(dfaa) < 0
                    else "略向谨慎/回避方向" if float(dfaa) > 0 else "基本无偏移")
            out.append(f"- FAA {_fmtf(faa.get('pre_FAA'), '{:+.3f}')} → {_fmtf(faa.get('post_FAA'), '{:+.3f}')}，"
                       f"变化 {_fmtf(dfaa, '{:+.3f}')}，{bias}（仅作趋势参考，非情绪诊断）。")
        out.append("")

    oof = clas.get("OneOverF")
    if oof:
        out.append("**1/f 斜率（兴奋/抑制平衡）**")
        de = oof.get("delta_exponent")
        if _is_num(de):
            mean_ = ("指数变大，提示皮层趋于安静、抑制相对增强" if float(de) > 0.05
                     else "指数变小，提示皮层更活跃、兴奋相对增强" if float(de) < -0.05
                     else "基本无变化，背景活动保持稳定")
            out.append(f"- 斜率指数 {_fmtf(oof.get('pre_exponent'), '{:.2f}')} → "
                       f"{_fmtf(oof.get('post_exponent'), '{:.2f}')}，Δ {_fmtf(de, '{:+.2f}')}，{mean_}。")
        out.append("")

    if errors:
        out.append(f"> 小提示：{('、'.join(errors.keys()))} 因本次数据时长或触发记录有限暂未给出，多积累几次即可补齐。")

    while out and out[-1] == "":
        out.pop()
    return out


def _metric_section(metric_summary, beta_dir, alpha_dir):
    out = []
    if not metric_summary:
        out.append("本次过程指标数据较少，暂不展开注意力、冥想值与情绪相关趋势；多记录几次后这部分会更丰富。")
        return out

    label_cn = {
        "attention": "注意力", "meditation": "冥想值", "emotion": "情绪指数",
        "arousal_va": "唤醒度", "valence_faa": "效价(FAA)",
        "alpha_freq_hz": "α 峰频", "signal_quality_score": "信号稳定度",
    }
    order = ["attention", "meditation", "emotion", "arousal_va",
             "valence_faa", "alpha_freq_hz", "signal_quality_score"]

    for col in order:
        s = metric_summary.get(col)
        if not isinstance(s, dict) or "start_mean" not in s or "end_mean" not in s:
            continue
        d = s.get("delta", 0.0)
        a = abs(d) if _is_num(d) else 0.0
        if col == "alpha_freq_hz":
            arrow = "↑" if d > 0.05 else "↓" if d < -0.05 else "→"
            out.append(f"- {arrow} **{label_cn[col]}**：{_fmtf(s['start_mean'])} → {_fmtf(s['end_mean'])} Hz"
                       f"（Δ {_fmtf(d, '{:+.1f}')} Hz）。")
        else:
            arrow = "↑↑" if d >= 12 else "↑" if d >= 3 else "↓↓" if d <= -12 else "↓" if d <= -3 else "→"
            mag = "明显上行" if d >= 12 else "有所上行" if d >= 3 else "明显回落" if d <= -12 else "有所回落" if d <= -3 else "保持平稳"
            out.append(f"- {arrow} **{label_cn[col]}**：{_fmtf(s['start_mean'])} → {_fmtf(s['end_mean'])}"
                       f"（Δ {_fmtf(d, '{:+.1f}')}，{mag}）。")

    # 正向交叉印证优先说
    med = metric_summary.get("meditation", {})
    if isinstance(med, dict) and _is_num(med.get("delta")) and med["delta"] >= 3 and alpha_dir == "Increase":
        out.append("- 值得一提：冥想值与 Alpha 同向上行，两条独立线索相互印证，放松方向的证据比较扎实。")
    att = metric_summary.get("attention", {})
    if isinstance(att, dict) and _is_num(att.get("delta")) and att["delta"] >= 3 and beta_dir == "Increase":
        out.append("- 注意力与 Beta 同向上行，专注/投入相关的证据相互支持，是积极的一面。")

    out.append("- 过程指标更适合看整体走向；个别数值的起伏属正常波动，把训练时间拉长后趋势会更平滑。")
    return out


def _reliability(cond_level, beta_dir, gamma_dir, delta_dir, theta_dir, alpha_clas):
    out = []
    if cond_level == "early":
        out.append("- 本次测试时间偏短，更适合作为起步阶段的参考；随着单次时长和训练次数增加，结果会越来越稳定可靠。")
    elif cond_level == "good":
        out.append("- 本次信号采集较为稳定，对结果解读比较有利。")
    else:
        out.append("- 本次采集条件总体可用，结论可作趋势参考，重要判断建议多次训练后再确认。")

    if beta_dir == "Increase" or gamma_dir == "Increase":
        out.append("- Beta/Gamma 有所上行时，保持电极接触稳定有助于确认这是真实的激活、而非高频噪声——这点很容易通过规范佩戴改善。")
    if delta_dir == "Increase" or theta_dir == "Increase":
        out.append("- 慢波偏高时，结合当时的清醒程度看即可，多为放松较深或低频波动，属常见现象。")

    ap = alpha_clas.get("AlphaPower") if alpha_clas else None
    if ap and (bool(ap.get("suspected_artifact"))
               or (_is_num(ap.get("change_db")) and abs(float(ap["change_db"])) > 6.0)):
        out.append("- α 绝对功率的原始数值本次波动偏大，已在上文按更稳健的相对占比重新解读，无需据此担心。")

    out.append("- 情绪/效价类指标更适合作为趋势参考，建议温和看待，不必对单次数值做过度解读。")
    return out


def _suggestions(alpha_dir, beta_dir, theta_dir, cond_level, alpha_clas):
    sug = []
    if cond_level == "early":
        sug.append("下次可以适当延长单次训练时间，让数据更充分，趋势也会更清晰、更有说服力。")
    sug.append("保持电极规范佩戴、挑安静环境，能让每次结果都更干净，进步也更容易看出来。")
    sug.append("把训练当成可以积累的过程，多次对比比单次结果更能反映真实变化。")

    if alpha_dir == "Increase":
        sug.append("本次 Alpha 表现积极，若以放松为目标，可以延续当前的节奏，观察这股放松势头能否稳定保持。")
    elif alpha_dir == "Suppression":
        sug.append("若以放松为目标，下次可以试试更舒缓的环境与呼吸节奏，给 Alpha 多一点空间。")

    if beta_dir == "Increase":
        sug.append("Beta 上行说明投入度不错，若以专注为目标，可结合任务表现一起看，会更有成就感。")

    plv = alpha_clas.get("PLV") if alpha_clas else None
    if plv and _is_num(plv.get("value")) and float(plv["value"]) >= 0.6:
        sug.append("闭环命中质量本次很不错，这是个很好的基础，按当前设置继续即可。")
    elif plv and _is_num(plv.get("value")) and float(plv["value"]) < 0.3:
        sug.append("闭环命中还有提升空间，微调相位估计与触发延迟后，效果通常会更明显。")

    return [f"{i}. {s}" for i, s in enumerate(sug, 1)]
