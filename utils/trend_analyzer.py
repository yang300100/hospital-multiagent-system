#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
纵向趋势分析与预测 — 纯 Python 统计学实现。

提供:
- 线性回归趋势分析 (斜率、截距、R²、p 值)
- CUSUM 变化点检测
- 线性外推预测 (带置信区间)
- 阶段对比 (基线 vs 干预, Cohen's d 效应量)
- 改善率计算与应答者分类 (super-responder / responder / slow-responder / non-responder)
- 最小临床重要差异 (MCID) 分析
- 移动平均与指数平滑
- Welch t 检验近似
- 综合趋势报告生成
- Chart.js 可视化数据结构生成

纯 Python 实现，仅依赖 math 与 statistics 模块，无 numpy/scipy 依赖。
"""

from __future__ import annotations

import logging
import math
import statistics
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger("Hospital-MultiAgent-System")

# ============================================================================ #
# 统计工具函数 (无外部依赖)
# ============================================================================ #


def _normal_cdf(x: float) -> float:
    """
    标准正态累积分布函数近似 (Abramowitz & Stegun 7.1.26)。
    误差 < 1.5e-7。
    """
    if x < 0:
        return 1.0 - _normal_cdf(-x)
    b0 = 0.2316419
    b1 = 0.319381530
    b2 = -0.356563782
    b3 = 1.781477937
    b4 = -1.821255978
    b5 = 1.330274429
    t_val = 1.0 / (1.0 + b0 * x)
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)
    poly = b1 * t_val + b2 * t_val ** 2 + b3 * t_val ** 3 + b4 * t_val ** 4 + b5 * t_val ** 5
    return 1.0 - pdf * poly


def _t_distribution_cdf(t: float, df: float) -> float:
    """
    学生 t 分布累积分布函数近似 (Gaußer 近似)。
    用于小样本 t 检验 p 值计算。
    """
    if df < 1:
        return _normal_cdf(t)
    if df > 30:
        return _normal_cdf(t)
    x = t * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + t * t / (2.0 * df))
    return _normal_cdf(x)


def _inverse_normal_cdf(p: float) -> float:
    """
    标准正态逆累积分布函数近似 (Odeh & Evans)。
    用于计算置信区间临界值。
    """
    if p <= 0.0:
        return -10.0
    if p >= 1.0:
        return 10.0
    if p > 0.5:
        return -_inverse_normal_cdf(1.0 - p)

    a1 = -39.6968302866538
    a2 = 220.9460984245205
    a3 = -275.9285104469687
    a4 = 138.3577518672690
    a5 = -30.66479806614716
    a6 = 2.506628277459239

    b1 = -54.47609879822406
    b2 = 161.5858368580409
    b3 = -155.6989798598866
    b4 = 66.80131188771972
    b5 = -13.28068155288572

    c1 = -7.784894002430293E-03
    c2 = -0.3223964580411365
    c3 = -2.400758277161838
    c4 = -2.549732539343734
    c5 = 4.374664141464968
    c6 = 2.938163982698783

    d1 = 7.784695709041462E-03
    d2 = 0.3224671290700398
    d3 = 2.445134137142996
    d4 = 3.754408661907416

    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        num = ((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6
        den = (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        return num / den
    else:
        q = p - 0.5
        r = q * q
        num = ((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6
        den = ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0
        return q * num / den


def _safe_mean(values: List[float], default: float = 0.0) -> float:
    """安全均值计算，空列表返回默认值。"""
    return float(statistics.mean(values)) if values else default


def _safe_stdev(values: List[float], default: float = 0.0) -> float:
    """安全标准差计算，少于 2 个值时返回默认值。"""
    if len(values) < 2:
        return default
    return float(statistics.stdev(values))


def _safe_variance(values: List[float], default: float = 0.0) -> float:
    """安全方差计算 (样本方差)。"""
    if len(values) < 2:
        return default
    return float(statistics.variance(values))


def _extract_timestamps(
    measurements: List[Dict[str, Any]],
) -> List[float]:
    """
    从测量记录列表中提取数值时间戳 (Unix epoch 秒)。

    支持 timestamp_utc (ISO 格式字符串)、timestamp (浮点)、date (字符串)。
    """
    tss: List[float] = []
    for m in measurements:
        ts_found: Optional[float] = None
        # 优先使用 timestamp_utc
        if "timestamp_utc" in m:
            raw = m["timestamp_utc"]
            if isinstance(raw, (int, float)):
                ts_found = float(raw)
            elif isinstance(raw, str):
                try:
                    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                    ts_found = dt.timestamp()
                except (ValueError, TypeError):
                    pass
        if ts_found is None and "timestamp" in m:
            ts_found = float(m["timestamp"])
        if ts_found is None and "date" in m:
            try:
                dt = datetime.fromisoformat(str(m["date"]))
                ts_found = dt.timestamp()
            except (ValueError, TypeError):
                pass
        if ts_found is not None:
            tss.append(ts_found)
    return tss


def _extract_values(
    measurements: List[Dict[str, Any]],
    value_key: str = "value",
) -> List[float]:
    """
    从测量记录列表中提取数值，支持 'value'、'angle'、'score' 等键名。
    同时会检查嵌套键 (如 measurements → value)。
    """
    vals: List[float] = []
    for m in measurements:
        v: Optional[float] = None
        for key in [value_key, "value", "angle", "score"]:
            if key in m and isinstance(m[key], (int, float)):
                v = float(m[key])
                break
        # 检查嵌套结构: e.g. {"measurements": {"rom": 45}}
        if v is None and "measurements" in m and isinstance(m["measurements"], dict):
            inner = m["measurements"]
            for key in [value_key, "value", "angle", "score", "rom"]:
                if key in inner and isinstance(inner[key], (int, float)):
                    v = float(inner[key])
                    break
        if v is not None:
            vals.append(v)
    return vals


def _extract_measurement_time_and_value(
    measurements: List[Dict[str, Any]],
    value_key: str = "value",
) -> Tuple[List[float], List[float]]:
    """同时提取时间戳和值，返回 (timestamps, values)，按时间排序。"""
    pairs: List[Tuple[float, float]] = []
    for m in measurements:
        ts: Optional[float] = None
        val: Optional[float] = None

        # 时间戳
        for ts_key in ("timestamp_utc", "timestamp", "date"):
            if ts_key in m:
                raw = m[ts_key]
                if isinstance(raw, (int, float)):
                    ts = float(raw)
                elif isinstance(raw, str):
                    try:
                        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                        ts = dt.timestamp()
                    except (ValueError, TypeError):
                        pass
                if ts is not None:
                    break

        # 数值
        for v_key in (value_key, "value", "angle", "score"):
            if v_key in m and isinstance(m[v_key], (int, float)):
                val = float(m[v_key])
                break
        if val is None and "measurements" in m and isinstance(m["measurements"], dict):
            inner = m["measurements"]
            for v_key in (value_key, "value", "angle", "score", "rom"):
                if v_key in inner and isinstance(inner[v_key], (int, float)):
                    val = float(inner[v_key])
                    break

        if val is not None:
            # 无时间戳时使用序号
            if ts is None:
                ts = float(len(pairs))
            pairs.append((ts, val))

    # 按时间升序
    pairs.sort(key=lambda p: p[0])
    if not pairs:
        return [], []
    return [p[0] for p in pairs], [p[1] for p in pairs]


# ============================================================================ #
# 移动平均与指数平滑
# ============================================================================ #


def moving_average(
    values: List[float],
    window: int = 3,
) -> List[float]:
    """
    移动平均平滑 (居中窗口，边界截断)。

    Args:
        values: 输入值序列
        window: 平滑窗口大小 (奇数居中，偶数前偏)

    Returns:
        平滑后序列 (与输入等长)
    """
    n = len(values)
    if window < 1 or n == 0:
        return list(values)
    if window >= n:
        avg = _safe_mean(values)
        return [round(avg, 4)] * n

    result: List[float] = []
    half = window // 2

    for i in range(n):
        if window % 2 == 1:
            start = max(0, i - half)
            end = min(n, i + half + 1)
        else:
            start = max(0, i - half + 1)
            end = min(n, i + half + 1)
        seg = values[start:end]
        result.append(round(_safe_mean(seg), 4))
    return result


def exponential_smoothing(
    values: List[float],
    alpha: float = 0.3,
    initial_value: Optional[float] = None,
) -> List[float]:
    """
    单指数平滑 (Simple Exponential Smoothing)。

    s_0 = initial_value 或 x_0
    s_t = alpha * x_t + (1 - alpha) * s_{t-1}

    Args:
        values: 输入值序列
        alpha: 平滑因子 (0 < alpha <= 1)，越大越响应近期变化
        initial_value: 初始平滑值 (None = 使用第一个观测值)

    Returns:
        平滑后序列 (与输入等长)
    """
    n = len(values)
    if n == 0:
        return []
    alpha = max(0.0, min(1.0, alpha))
    result: List[float] = []
    smoothed = initial_value if initial_value is not None else values[0]
    for x in values:
        smoothed = alpha * x + (1.0 - alpha) * smoothed
        result.append(round(smoothed, 4))
    return result


def double_exponential_smoothing(
    values: List[float],
    alpha: float = 0.3,
    beta: float = 0.1,
) -> Dict[str, Any]:
    """
    双指数平滑 (Holt's Linear Trend Method) — 带趋势的指数平滑。

    适用于有趋势的时间序列预测。

    Args:
        values: 输入值序列
        alpha: 水平平滑因子 (0 < alpha < 1)
        beta: 趋势平滑因子 (0 < beta < 1)

    Returns:
        {
            smoothed: 平滑后水平序列,
            trend: 趋势估计序列,
            forecast_1step: 一步预测序列,
            alpha, beta
        }
    """
    n = len(values)
    if n < 2:
        m = values[0] if values else 0.0
        return {
            "smoothed": [m] if values else [],
            "trend": [0.0] if values else [],
            "forecast_1step": [m] if values else [],
            "alpha": alpha,
            "beta": beta,
        }

    alpha = max(0.0, min(1.0, alpha))
    beta = max(0.0, min(1.0, beta))

    smoothed: List[float] = []
    trend: List[float] = []
    forecast: List[float] = []

    level = values[0]
    slope = values[1] - values[0] if n >= 2 else 0.0

    for i, x in enumerate(values):
        if i == 0:
            smoothed.append(round(level, 4))
            trend.append(round(slope, 4))
            forecast.append(round(level, 4))
        else:
            prev_level = level
            prev_slope = slope
            level = alpha * x + (1.0 - alpha) * (prev_level + prev_slope)
            slope = beta * (level - prev_level) + (1.0 - beta) * prev_slope
            smoothed.append(round(level, 4))
            trend.append(round(slope, 4))
            forecast.append(round(prev_level + prev_slope, 4))

    return {
        "smoothed": smoothed,
        "trend": trend,
        "forecast_1step": forecast,
        "alpha": alpha,
        "beta": beta,
    }


# ============================================================================ #
# 简单线性回归 (核心统计引擎)
# ============================================================================ #


def simple_linear_regression(
    x: List[float],
    y: List[float],
) -> Dict[str, Any]:
    """
    简单线性回归: y = slope * x + intercept。

    返回完整的回归诊断统计量。

    Args:
        x: 自变量序列
        y: 因变量序列

    Returns:
        {
            slope, intercept, r_squared, p_value,
            std_err_slope, std_err_intercept, t_statistic,
            residuals, regression_line, sample_size, degrees_of_freedom
        }
    """
    n = len(x)
    if n != len(y) or n < 2:
        return {
            "slope": 0.0,
            "intercept": 0.0,
            "r_squared": 0.0,
            "p_value": 1.0,
            "std_err_slope": 0.0,
            "std_err_intercept": 0.0,
            "t_statistic": None,
            "residuals": [],
            "regression_line": [],
            "sample_size": n,
            "degrees_of_freedom": 0,
            "error": "insufficient_data" if n < 2 else "length_mismatch",
        }

    mean_x = _safe_mean(x)
    mean_y = _safe_mean(y)

    ss_x = sum((xi - mean_x) ** 2 for xi in x)
    ss_y = sum((yi - mean_y) ** 2 for yi in y)
    ss_xy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))

    if abs(ss_x) < 1e-12:
        slope = 0.0
        intercept = mean_y
    else:
        slope = ss_xy / ss_x
        intercept = mean_y - slope * mean_x

    # R²
    if abs(ss_y) < 1e-12:
        r_squared = 1.0
    else:
        ss_res = sum((yi - (slope * xi + intercept)) ** 2 for xi, yi in zip(x, y))
        r_squared = 1.0 - (ss_res / ss_y)
    r_squared = max(0.0, min(1.0, r_squared))

    residuals = [yi - (slope * xi + intercept) for xi, yi in zip(x, y)]
    regression_line = [slope * xi + intercept for xi in x]

    # 标准误与 p 值
    t_stat: Optional[float] = None
    if n > 2:
        ss_res_val = sum(r ** 2 for r in residuals)
        mse = ss_res_val / (n - 2)
        if ss_x > 1e-12:
            std_err_slope = math.sqrt(mse / ss_x)
            std_err_intercept = math.sqrt(mse * (1.0 / n + mean_x ** 2 / ss_x))
        else:
            std_err_slope = 0.0
            std_err_intercept = 0.0
        if std_err_slope > 1e-12:
            t_stat = slope / std_err_slope
            df_val = n - 2
            p_value = 2.0 * (1.0 - _t_distribution_cdf(abs(t_stat), float(df_val)))
        else:
            p_value = 1.0
    else:
        std_err_slope = 0.0
        std_err_intercept = 0.0
        p_value = 1.0

    return {
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "r_squared": round(r_squared, 4),
        "p_value": round(p_value, 6),
        "std_err_slope": round(std_err_slope, 6),
        "std_err_intercept": round(std_err_intercept, 6),
        "t_statistic": round(t_stat, 4) if t_stat is not None else None,
        "residuals": [round(r, 4) for r in residuals],
        "regression_line": [round(v, 4) for v in regression_line],
        "sample_size": n,
        "degrees_of_freedom": max(0, n - 2),
    }


# ============================================================================ #
# Welch's t-test
# ============================================================================ #


def welch_t_test(
    group1: List[float],
    group2: List[float],
) -> Dict[str, Any]:
    """
    Welch's t-test (不等方差 t 检验) 的纯 Python 实现。

    比较两个独立样本的均值差异显著性，不假设方差相等。

    Args:
        group1: 第一组样本
        group2: 第二组样本

    Returns:
        {
            t_statistic, p_value, mean_diff,
            mean1, mean2, std1, std2,
            confidence_interval_95, degrees_of_freedom,
            significant, sample_size_1, sample_size_2
        }
    """
    n1 = len(group1)
    n2 = len(group2)

    if n1 < 2 or n2 < 2:
        return {
            "t_statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": 0.0,
            "mean1": _safe_mean(group1),
            "mean2": _safe_mean(group2),
            "std1": _safe_stdev(group1),
            "std2": _safe_stdev(group2),
            "confidence_interval_95": [0.0, 0.0],
            "degrees_of_freedom": 0.0,
            "significant": False,
            "sample_size_1": n1,
            "sample_size_2": n2,
            "error": "insufficient_data",
        }

    mean1 = _safe_mean(group1)
    mean2 = _safe_mean(group2)
    var1 = _safe_variance(group1)
    var2 = _safe_variance(group2)

    se1 = var1 / n1
    se2 = var2 / n2
    se_diff = math.sqrt(se1 + se2)

    if se_diff < 1e-12:
        t_stat = 0.0
        p_value = 1.0
        df_val = float(n1 + n2 - 2)
    else:
        t_stat = (mean1 - mean2) / se_diff

        # Welch-Satterthwaite 自由度
        numerator = (se1 + se2) ** 2
        denominator = (se1 ** 2) / (n1 - 1) + (se2 ** 2) / (n2 - 1)
        if denominator < 1e-12:
            df_val = float(n1 + n2 - 2)
        else:
            df_val = numerator / denominator

        p_value = 2.0 * (1.0 - _t_distribution_cdf(abs(t_stat), df_val))

    # 95% 置信区间
    critical_t = _inverse_normal_cdf(0.975)  # ~1.96
    ci_margin = critical_t * se_diff
    ci_lower = (mean1 - mean2) - ci_margin
    ci_upper = (mean1 - mean2) + ci_margin

    return {
        "t_statistic": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "mean_diff": round(mean1 - mean2, 4),
        "mean1": round(mean1, 4),
        "mean2": round(mean2, 4),
        "std1": round(_safe_stdev(group1), 4),
        "std2": round(_safe_stdev(group2), 4),
        "confidence_interval_95": [round(ci_lower, 4), round(ci_upper, 4)],
        "degrees_of_freedom": round(df_val, 2),
        "significant": bool(p_value < 0.05),
        "sample_size_1": n1,
        "sample_size_2": n2,
    }


# ============================================================================ #
# Cohen's d / Hedges' g 效应量
# ============================================================================ #


def cohens_d(
    group1: List[float],
    group2: List[float],
    paired: bool = False,
) -> Dict[str, Any]:
    """
    Cohen's d 效应量计算。

    效应量阈值 (传统): negligible < 0.2, small 0.2-0.5, medium 0.5-0.8, large >= 0.8。

    Args:
        group1: 第一组样本
        group2: 第二组样本
        paired: 是否配对设计

    Returns:
        {cohens_d, effect_size, interpretation, pooled_std, mean_diff}
    """
    n1 = len(group1)
    n2 = len(group2)

    if n1 < 2 or n2 < 2:
        return {
            "cohens_d": 0.0,
            "effect_size": 0.0,
            "interpretation": "insufficient_data",
            "pooled_std": 0.0,
            "mean_diff": 0.0,
        }

    mean1 = _safe_mean(group1)
    mean2 = _safe_mean(group2)
    mean_diff = mean1 - mean2

    if paired and n1 == n2:
        diffs = [group1[i] - group2[i] for i in range(n1)]
        pooled_std = _safe_stdev(diffs)
    else:
        var1 = _safe_variance(group1)
        var2 = _safe_variance(group2)
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        pooled_std = math.sqrt(pooled_var) if pooled_var > 0 else 0.0

    if pooled_std < 1e-12:
        d_val = 0.0
    else:
        d_val = mean_diff / pooled_std

    abs_d = abs(d_val)
    if abs_d < 0.2:
        interpretation = "negligible"
    elif abs_d < 0.5:
        interpretation = "small"
    elif abs_d < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"

    return {
        "cohens_d": round(d_val, 4),
        "effect_size": round(abs_d, 4),
        "interpretation": interpretation,
        "pooled_std": round(pooled_std, 4),
        "mean_diff": round(mean_diff, 4),
    }


def hedges_g(
    group1: List[float],
    group2: List[float],
) -> Dict[str, Any]:
    """
    Hedges' g (小样本校正效应量)。

    当 n < 20 时，Hedges' g 比 Cohen's d 更准确。

    Args:
        group1: 第一组样本
        group2: 第二组样本

    Returns:
        {hedges_g, correction_factor, effect_size, interpretation, ...}
    """
    d_result = cohens_d(group1, group2, paired=False)
    d_val = d_result["cohens_d"]

    n1 = len(group1)
    n2 = len(group2)
    df_val = n1 + n2 - 2

    if df_val > 0:
        correction = 1.0 - (3.0 / (4.0 * df_val - 1.0))
        g_val = d_val * correction
    else:
        correction = 1.0
        g_val = d_val

    abs_g = abs(g_val)
    if abs_g < 0.2:
        interpretation = "negligible"
    elif abs_g < 0.5:
        interpretation = "small"
    elif abs_g < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"

    return {
        "hedges_g": round(g_val, 4),
        "correction_factor": round(correction, 4),
        "effect_size": round(abs_g, 4),
        "interpretation": interpretation,
        "cohens_d": round(d_val, 4),
        "pooled_std": d_result["pooled_std"],
        "mean_diff": d_result["mean_diff"],
    }


# ============================================================================ #
# CUSUM 变化点检测
# ============================================================================ #


def cusum_change_detection(
    values: List[float],
    reference: Optional[float] = None,
    decision_interval: float = 4.0,
    drift: float = 0.5,
) -> Dict[str, Any]:
    """
    CUSUM (Cumulative Sum) 变化点检测。

    同时运行上侧 (C+, 检测均值增大) 和下侧 (C-, 检测均值减小) 控制图。
    当 C+ 或 C- 超过决策区间 H 时，标记为变化点。

    参数选择:
    - drift = 0.5 (小漂移敏感), 1.0 (中等漂移), 1.5 (仅检测大漂移)
    - decision_interval = 4 或 5 (常用值, 对应 ARL ≈ 164-336 在受控状态下)

    Args:
        values: 数值序列
        reference: 参考均值 (None = 使用整体均值)
        decision_interval: 决策区间 H (以标准差倍数计, 典型 4-5)
        drift: 最小可检测漂移 k (以标准差倍数计, 典型 0.5)

    Returns:
        {
            cusum_positive: C+ 序列,
            cusum_negative: C- 序列,
            change_points: 检测到的变化点列表 [{index, type, cusum_value, threshold}],
            reference_mean, decision_interval, drift_parameter, sample_size
        }
    """
    n = len(values)
    if n < 3:
        return {
            "cusum_positive": [],
            "cusum_negative": [],
            "change_points": [],
            "reference_mean": reference if reference is not None else (_safe_mean(values) if values else 0.0),
            "decision_interval": decision_interval,
            "drift_parameter": drift,
            "sample_size": n,
            "error": "insufficient_data",
        }

    mu = reference if reference is not None else _safe_mean(values)
    sigma = _safe_stdev(values, default=1.0)
    if sigma < 1e-9:
        sigma = 1.0

    k = drift * sigma
    h = decision_interval * sigma

    c_pos_list: List[float] = [0.0]
    c_neg_list: List[float] = [0.0]
    change_points: List[Dict[str, Any]] = []
    c_pos_active = False
    c_neg_active = False

    for i in range(n):
        xi = values[i]
        diff = xi - mu

        cp_prev = c_pos_list[-1]
        cp_new = max(0.0, cp_prev + diff - k)
        c_pos_list.append(cp_new)

        cn_prev = c_neg_list[-1]
        cn_new = max(0.0, cn_prev - diff - k)
        c_neg_list.append(cn_new)

        if cp_new > h:
            if not c_pos_active:
                change_points.append({
                    "index": i,
                    "type": "upward_shift",
                    "cusum_value": round(cp_new, 4),
                    "threshold": round(h, 4),
                    "value_at_change": round(xi, 4),
                })
                c_pos_active = True
        else:
            c_pos_active = False

        if cn_new > h:
            if not c_neg_active:
                change_points.append({
                    "index": i,
                    "type": "downward_shift",
                    "cusum_value": round(cn_new, 4),
                    "threshold": round(h, 4),
                    "value_at_change": round(xi, 4),
                })
                c_neg_active = True
        else:
            c_neg_active = False

    return {
        "cusum_positive": [round(v, 4) for v in c_pos_list[1:]],
        "cusum_negative": [round(v, 4) for v in c_neg_list[1:]],
        "change_points": change_points,
        "reference_mean": round(mu, 4),
        "decision_interval": round(h, 4),
        "drift_parameter": round(k, 4),
        "sample_size": n,
        "any_change_detected": len(change_points) > 0,
    }


# ============================================================================ #
# TrendAnalyzer 类
# ============================================================================ #


class TrendAnalyzer:
    """纵向趋势分析与预测引擎。

    提供完整的纵向测量数据分析能力:
    - 线性回归趋势分析
    - 变化点检测 (CUSUM)
    - 线性外推预测
    - 阶段对比分析 (基线 vs 干预)
    - 改善率与应答者分类
    - MCID 分析
    - 综合趋势报告生成
    - Chart.js 可视化数据生成

    所有统计方法均为纯 Python 实现，无 numpy/scipy 依赖。
    """

    def __init__(
        self,
        memory_system: Optional[Any] = None,
        settings: Optional[Any] = None,
        patient_id: str = "",
        value_key: str = "value",
        time_key: str = "timestamp_utc",
    ) -> None:
        """
        Args:
            memory_system: MemorySystem 实例（用于加载历史数据）
            settings: Settings 配置实例
            patient_id: 患者标识符 (用于报告)
            value_key: 提取测量值时的默认键名
            time_key: 提取时间戳时的默认键名
        """
        self.memory_system = memory_system
        self.settings = settings
        self.patient_id = patient_id
        self.value_key = value_key
        self.time_key = time_key
        # 从 settings 加载趋势分析参数
        self.min_data_points = 3
        self.prediction_horizon_days = 30
        self.mcid_thresholds: Dict[str, float] = {}
        if settings is not None:
            try:
                self.min_data_points = int(getattr(settings, "trend_min_data_points", 3))
                self.prediction_horizon_days = int(getattr(settings, "trend_prediction_horizon_days", 30))
            except Exception:
                pass
        logger.info(
            "TrendAnalyzer 初始化完成 (patient=%s, value_key=%s, min_points=%d)",
            patient_id or "unspecified",
            value_key,
            self.min_data_points,
        )

    # ================================================================== #
    # 1. compute_trend — 线性回归趋势分析
    # ================================================================== #

    def compute_trend(
        self,
        measurements: List[Dict[str, Any]],
        value_key: Optional[str] = None,
        time_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        对测量记录进行线性回归趋势分析。

        提取每条记录中的时间戳和测量值，执行线性回归，返回完整的趋势诊断。

        Args:
            measurements: 测量记录列表，每条为包含时间戳和数值的字典
            value_key: 提取数值的键名 (None = 使用初始化时的默认值)
            time_key: 提取时间戳的键名 (None = 使用初始化时的默认值)

        Returns:
            {
                slope, slope_per_week, intercept, r_squared, p_value,
                direction, significance, confidence,
                regression_line, residuals, durbin_watson,
                sample_size, mean_value, std_value,
                start_date, end_date, duration_days
            }
        """
        vk = value_key or self.value_key
        tk = time_key or self.time_key

        # 自动适配 List[float] 输入：将纯数值包装为带生成时间戳的字典
        if measurements and isinstance(measurements[0], (int, float)):
            base_ts = datetime.now(timezone.utc).timestamp()
            measurements = [
                {"value": float(v), "timestamp_utc": base_ts + i * 86400}
                for i, v in enumerate(measurements)
            ]

        timestamps, values = _extract_measurement_time_and_value(measurements, value_key=vk)

        n = len(values)
        if n < 2:
            return {
                "slope": 0.0,
                "slope_per_week": 0.0,
                "intercept": 0.0,
                "r_squared": 0.0,
                "p_value": 1.0,
                "direction": "stable",
                "significance": "not_significant",
                "confidence": "insufficient_data",
                "regression_line": values,
                "residuals": [],
                "durbin_watson": None,
                "sample_size": n,
                "mean_value": _safe_mean(values),
                "std_value": _safe_stdev(values),
                "start_date": None,
                "end_date": None,
                "duration_days": 0.0,
            }

        # 使用相对于第一个时间戳的天数列作为 x
        t0 = timestamps[0]
        x_days = [(ts - t0) / 86400.0 for ts in timestamps]

        reg = simple_linear_regression(x_days, values)

        # 方向判断
        threshold = 0.01 * abs(_safe_mean(values)) if abs(_safe_mean(values)) > 1e-6 else 0.1
        slope = reg["slope"]
        if abs(slope) < max(threshold, 1e-4):
            direction = "stable"
        elif slope > 0:
            direction = "improving"
        else:
            direction = "declining"

        # 显著性
        p_val = reg["p_value"]
        if p_val < 0.01:
            significance = "highly_significant"
        elif p_val < 0.05:
            significance = "significant"
        elif p_val < 0.10:
            significance = "marginally_significant"
        else:
            significance = "not_significant"

        # 置信度
        r2 = reg["r_squared"]
        if r2 > 0.7 and n >= 8:
            confidence = "high"
        elif r2 > 0.4 or n >= 5:
            confidence = "moderate"
        else:
            confidence = "low"

        # Durbin-Watson 统计 (自相关检测)
        residuals = reg["residuals"]
        dw = None
        if len(residuals) >= 3:
            dw_num = sum((residuals[i] - residuals[i - 1]) ** 2 for i in range(1, len(residuals)))
            dw_den = sum(r ** 2 for r in residuals)
            if dw_den > 0:
                dw = dw_num / dw_den

        # 日期范围
        start_date = None
        end_date = None
        if timestamps:
            start_date = datetime.fromtimestamp(timestamps[0], tz=timezone.utc).isoformat()
            end_date = datetime.fromtimestamp(timestamps[-1], tz=timezone.utc).isoformat()
        duration_days = (timestamps[-1] - timestamps[0]) / 86400.0 if len(timestamps) >= 2 else 0.0

        return {
            "slope": round(slope, 6),
            "intercept": round(reg["intercept"], 6),
            "slope_per_week": round(slope * 7.0, 6),
            "r_squared": round(r2, 4),
            "p_value": round(p_val, 6),
            "direction": direction,
            "significance": significance,
            "confidence": confidence,
            "t_statistic": reg.get("t_statistic"),
            "std_err_slope": reg.get("std_err_slope", 0.0),
            "regression_line": [round(t0 + x * 86400.0) for x in x_days],
            "regression_values": [round(slope * x + reg["intercept"], 4) for x in x_days],
            "residuals": residuals,
            "durbin_watson": round(dw, 4) if dw is not None else None,
            "sample_size": n,
            "mean_value": round(_safe_mean(values), 4),
            "std_value": round(_safe_stdev(values), 4),
            "start_date": start_date,
            "end_date": end_date,
            "duration_days": round(duration_days, 2),
        }

    # ================================================================== #
    # 2. detect_change_points — CUSUM 变化检测
    # ================================================================== #

    def detect_change_points(
        self,
        measurements: List[Dict[str, Any]],
        value_key: Optional[str] = None,
        decision_interval: float = 4.0,
        drift: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """
        使用 CUSUM 算法检测测量序列中的变化点 (均值漂移)。

        Args:
            measurements: 测量记录列表
            value_key: 提取数值的键名
            decision_interval: 决策区间 H (以标准差倍数计)
            drift: 最小可检测漂移 k (以标准差倍数计)

        Returns:
            变化点列表 [{index, timestamp, type, cusum_value, threshold, value}]
        """
        timestamps, values = _extract_measurement_time_and_value(
            measurements, value_key=value_key or self.value_key
        )

        if len(values) < 3:
            return []

        cusum_result = cusum_change_detection(
            values,
            reference=None,
            decision_interval=decision_interval,
            drift=drift,
        )

        enriched: List[Dict[str, Any]] = []
        for cp in cusum_result["change_points"]:
            idx = cp["index"]
            entry = dict(cp)
            if idx < len(timestamps):
                entry["timestamp"] = timestamps[idx]
                entry["date"] = datetime.fromtimestamp(
                    timestamps[idx], tz=timezone.utc
                ).isoformat()
            else:
                entry["timestamp"] = None
                entry["date"] = None
            entry["value"] = values[idx] if idx < len(values) else None
            enriched.append(entry)

        return enriched

    # ================================================================== #
    # 3. predict_future_values — 线性外推预测
    # ================================================================== #

    def predict_future_values(
        self,
        measurements: List[Dict[str, Any]],
        days_ahead: int = 30,
        value_key: Optional[str] = None,
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """
        基于历史测量值的线性外推预测未来值。

        同时使用线性回归和指数平滑两种方法，并提供预测区间。

        Args:
            measurements: 测量记录列表
            days_ahead: 预测未来天数
            value_key: 提取数值的键名
            alpha: 显著性水平 (默认 0.05 对应 95% 预测区间)

        Returns:
            {
                predictions: [{day, predicted_regression, predicted_smoothing, ...}],
                summary: {final_predicted, confidence_interval, trend_direction, ...},
                method: "linear_regression + exponential_smoothing"
            }
        """
        timestamps, values = _extract_measurement_time_and_value(
            measurements, value_key=value_key or self.value_key
        )

        n = len(values)
        if n < 2:
            return {
                "predictions": [],
                "summary": {
                    "final_predicted": values[-1] if values else 0.0,
                    "confidence_interval_95": [values[-1] if values else 0.0, values[-1] if values else 0.0],
                    "trend_direction": "insufficient_data",
                    "confidence_level": "low",
                    "r_squared": 0.0,
                },
                "method": "linear_regression + exponential_smoothing",
            }

        # 使用相对于最后一个测量日期的天数
        t0 = timestamps[0]
        x_days = [(ts - t0) / 86400.0 for ts in timestamps]

        reg = simple_linear_regression(x_days, values)
        slope = reg["slope"]
        intercept = reg["intercept"]
        r2 = reg["r_squared"]

        # 残差标准差
        if n > 2:
            residuals = [values[i] - (slope * x_days[i] + intercept) for i in range(n)]
            residual_std = math.sqrt(sum(r ** 2 for r in residuals) / (n - 2))
        else:
            residual_std = 0.0

        # 预测区间临界值
        z_critical = _inverse_normal_cdf(1.0 - alpha / 2.0)

        # 指数平滑用于短距预测
        exp_smoothed = exponential_smoothing(values, alpha=0.3)

        predictions: List[Dict[str, Any]] = []
        last_day = x_days[-1]

        for day_offset in range(1, days_ahead + 1):
            future_day = last_day + day_offset
            # 回归预测
            pred_reg = slope * future_day + intercept
            # 预测标准误 (包含参数不确定性和残差)
            x_diff = future_day - (_safe_mean(x_days))
            se_pred = residual_std * math.sqrt(1.0 + 1.0 / n + (x_diff ** 2) / max(
                sum((xi - _safe_mean(x_days)) ** 2 for xi in x_days), 1e-12
            )) if residual_std > 0 and n > 2 else residual_std
            margin = z_critical * se_pred if se_pred > 0 else 0.0

            # 平滑预测 (延续最后趋势)
            if n >= 2:
                last_trend = exp_smoothed[-1] - exp_smoothed[-2] if len(exp_smoothed) >= 2 else 0.0
            else:
                last_trend = 0.0
            pred_smooth = exp_smoothed[-1] + last_trend * day_offset

            predictions.append({
                "day_offset": day_offset,
                "date": datetime.fromtimestamp(
                    timestamps[-1] + day_offset * 86400, tz=timezone.utc
                ).isoformat() if timestamps else None,
                "predicted_regression": round(pred_reg, 4),
                "predicted_smoothing": round(pred_smooth, 4),
                "predicted_combined": round((pred_reg + pred_smooth) / 2.0, 4),
                "ci_lower": round(pred_reg - margin, 4),
                "ci_upper": round(pred_reg + margin, 4),
            })

        # 置信水平
        if r2 > 0.7 and n >= 8:
            confidence_level = "high"
        elif r2 > 0.4 or n >= 5:
            confidence_level = "moderate"
        else:
            confidence_level = "low"

        # 趋势方向
        if abs(slope) < 1e-4:
            direction = "stable"
        elif slope > 0:
            direction = "improving"
        else:
            direction = "declining"

        if predictions:
            final_pred = predictions[-1]["predicted_combined"]
            final_ci = [predictions[-1]["ci_lower"], predictions[-1]["ci_upper"]]
        else:
            final_pred = values[-1]
            final_ci = [values[-1], values[-1]]

        return {
            "predictions": predictions,
            "summary": {
                "final_predicted": round(final_pred, 4),
                "confidence_interval_95": [round(v, 4) for v in final_ci],
                "prediction_interval_95": [
                    round(predictions[-1]["ci_lower"], 4) if predictions else 0.0,
                    round(predictions[-1]["ci_upper"], 4) if predictions else 0.0,
                ],
                "trend_direction": direction,
                "confidence_level": confidence_level,
                "r_squared": r2,
                "slope_per_day": round(slope, 6),
                "slope_per_week": round(slope * 7, 6),
                "days_ahead": days_ahead,
            },
            "method": "linear_regression + exponential_smoothing",
            "alpha": alpha,
        }

    # ================================================================== #
    # 4. compare_phases — 阶段对比分析
    # ================================================================== #

    def compare_phases(
        self,
        baseline_phase: List[Dict[str, Any]],
        intervention_phase: List[Dict[str, Any]],
        value_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        对比基线阶段与干预阶段的测量，提供完整的疗效评估。

        包含: Welch's t-test、Cohen's d、Hedges' g、均值变化百分比。

        Args:
            baseline_phase: 基线期测量记录
            intervention_phase: 干预后测量记录
            value_key: 提取数值的键名

        Returns:
            {
                baseline_summary: {mean, std, n, min, max},
                intervention_summary: {mean, std, n, min, max},
                comparison: {
                    mean_difference, percent_change, t_test, cohens_d, hedges_g,
                    direction, clinical_judgment,
                }
            }
        """
        vk = value_key or self.value_key

        _, base_values = _extract_measurement_time_and_value(baseline_phase, value_key=vk)
        _, interv_values = _extract_measurement_time_and_value(intervention_phase, value_key=vk)

        n_base = len(base_values)
        n_interv = len(interv_values)

        if n_base < 2 or n_interv < 2:
            return {
                "baseline_summary": self._summarize_values(base_values),
                "intervention_summary": self._summarize_values(interv_values),
                "comparison": {
                    "mean_difference": 0.0,
                    "percent_change": 0.0,
                    "t_test": {"error": "insufficient_data"},
                    "cohens_d": {"cohens_d": 0.0, "interpretation": "insufficient_data"},
                    "hedges_g": {"hedges_g": 0.0, "interpretation": "insufficient_data"},
                    "direction": "insufficient_data",
                    "clinical_judgment": "insufficient_data",
                },
            }

        t_test = welch_t_test(base_values, interv_values)
        d_effect = cohens_d(interv_values, base_values, paired=False)
        g_effect = hedges_g(interv_values, base_values)

        mean_base = _safe_mean(base_values)
        mean_interv = _safe_mean(interv_values)
        mean_diff = mean_interv - mean_base
        pct_change = (mean_diff / mean_base * 100.0) if abs(mean_base) > 1e-9 else 0.0

        # 方向
        if abs(mean_diff) < 1e-6:
            direction = "no_change"
        elif mean_diff > 0:
            direction = "improvement"
        else:
            direction = "deterioration"

        # 临床判断
        d_abs = abs(d_effect["effect_size"])
        p_val = t_test["p_value"]
        if p_val < 0.05 and d_abs >= 0.5:
            clinical_judgment = "significant_with_meaningful_effect"
        elif p_val < 0.05 and d_abs < 0.5:
            clinical_judgment = "significant_but_small_effect"
        elif p_val >= 0.05 and d_abs >= 0.5:
            clinical_judgment = "not_significant_but_meaningful_effect"
        else:
            clinical_judgment = "no_significant_difference"

        return {
            "baseline_summary": self._summarize_values(base_values),
            "intervention_summary": self._summarize_values(interv_values),
            "comparison": {
                "mean_difference": round(mean_diff, 4),
                "percent_change": round(pct_change, 2),
                "t_test": t_test,
                "cohens_d": d_effect,
                "hedges_g": g_effect,
                "direction": direction,
                "clinical_judgment": clinical_judgment,
            },
        }

    # ================================================================== #
    # 5. compute_improvement_rate — 改善率
    # ================================================================== #

    def compute_improvement_rate(
        self,
        measurements: List[Dict[str, Any]],
        value_key: Optional[str] = None,
        unit: str = "degrees_per_week",
    ) -> float:
        """
        计算改善速率 (线性回归斜率转换为每周变化量)。

        Args:
            measurements: 测量记录列表
            value_key: 提取数值的键名
            unit: 输出单位标识 (仅影响标签，不影响数值: "degrees_per_week",
                  "score_per_week", "percent_per_week", "cm_per_week")

        Returns:
            每周改善速率 (浮点数)
        """
        trend = self.compute_trend(measurements, value_key=value_key)
        rate = trend.get("slope_per_week", trend.get("slope", 0.0) * 7.0)
        return round(rate, 6)

    # ================================================================== #
    # 6. classify_responder_status — 应答者分类
    # ================================================================== #

    def classify_responder_status(
        self,
        improvement_rate: float,
        expected_rate: float,
        mcid: Optional[float] = None,
    ) -> str:
        """
        根据改善率对患者应答状态进行分类。

        分类标准:
        - "super-responder": 改善速率 >= 2 * 预期速率
        - "responder": 改善速率 >= 预期速率
        - "slow-responder": 改善速率 > 0 但 < 预期速率
        - "non-responder": 改善速率 <= 0 (且未达到 MCID)

        Args:
            improvement_rate: 患者实际改善速率 (如 degrees/week)
            expected_rate: 预期改善速率 (如典型康复目标)
            mcid: 最小临床重要差异阈值 (可选, 用于 non-responder 精确定义)

        Returns:
            应答类别字符串
        """
        if abs(expected_rate) < 1e-12:
            if improvement_rate > 0:
                return "responder"
            return "non-responder"

        if improvement_rate >= 2.0 * expected_rate:
            return "super-responder"
        elif improvement_rate >= expected_rate:
            return "responder"
        elif improvement_rate > 0:
            return "slow-responder"
        else:
            if mcid is not None and improvement_rate < 0 and abs(improvement_rate) < mcid:
                return "non-responder"
            return "non-responder"

    # ================================================================== #
    # 7. compute_minimal_clinically_important_difference — MCID 分析
    # ================================================================== #

    def compute_minimal_clinically_important_difference(
        self,
        measurements: List[Dict[str, Any]],
        mcid_thresholds: Optional[Dict[str, float]] = None,
        value_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        最小临床重要差异 (MCID) 分析。

        评估患者的改善是否达到临床上有意义的最小变化量。
        支持分布法 (1/2 SD) 和基于锚定的阈值。

        Args:
            measurements: 测量记录列表 (至少包含两条: 治疗前和最近)
            mcid_thresholds: 用户提供的 MCID 阈值字典 (e.g. {"knee_flexion": 10.0})
            value_key: 提取数值的键名

        Returns:
            {
                first_measurement: 首次测量值,
                last_measurement: 最近测量值,
                absolute_change: 变化量,
                percent_change: 变化百分比,
                distribution_based_mcid: {half_sd, one_sd, one_third_sd},
                mcid_met: 是否达到 MCID,
                mcid_thresholds_used: 使用的阈值,
                interpretation: 临床解读
            }
        """
        timestamps, values = _extract_measurement_time_and_value(
            measurements, value_key=value_key or self.value_key
        )

        n = len(values)
        if n < 2:
            return {
                "first_measurement": values[0] if values else None,
                "last_measurement": values[0] if values else None,
                "absolute_change": 0.0,
                "percent_change": 0.0,
                "distribution_based_mcid": {},
                "mcid_met": False,
                "mcid_thresholds_used": {},
                "interpretation": "insufficient_data",
            }

        first_val = values[0]
        last_val = values[-1]
        abs_change = last_val - first_val
        pct_change = (abs_change / first_val * 100.0) if abs(first_val) > 1e-9 else 0.0

        # 分布法 MCID (基于基线标准差)
        baseline_std = _safe_stdev(values, default=0.0)
        dist_mcid = {
            "half_sd": round(baseline_std * 0.5, 4),
            "one_sd": round(baseline_std, 4),
            "one_third_sd": round(baseline_std / 3.0, 4),
            "standard_error_of_measurement": round(
                baseline_std * math.sqrt(1.0 - 0.85) if baseline_std > 0 else 0.0, 4
            ),  # SEM, 假设可靠性=0.85
        }

        # 判断 MCID
        mcid_threshold = 0.0
        mcid_met_method = ""
        thresholds_used: Dict[str, float] = {}

        # 用户指定阈值优先
        if mcid_thresholds:
            thresholds_used.update(mcid_thresholds)
            for label, thresh in mcid_thresholds.items():
                if abs(abs_change) >= thresh:
                    mcid_threshold = thresh
                    mcid_met_method = f"anchor_based:{label}"
                    break
                if thresh > mcid_threshold:
                    mcid_threshold = thresh

        # 回退到分布法 (1/2 SD)
        if mcid_met_method == "":
            thresholds_used["distribution_half_sd"] = dist_mcid["half_sd"]
            mcid_threshold = dist_mcid["half_sd"]
            mcid_met_method = "distribution_based:half_sd"

        mcid_met = abs(abs_change) >= mcid_threshold if mcid_threshold > 0 else True

        # 解读
        if n < 3:
            interpretation = "limited_data_for_reliable_mcid"
        elif mcid_met and abs_change > 0:
            interpretation = "clinically_meaningful_improvement"
        elif mcid_met and abs_change < 0:
            interpretation = "clinically_meaningful_deterioration"
        elif not mcid_met and abs_change > 0:
            interpretation = "improvement_below_mcid_threshold"
        elif not mcid_met and abs_change < 0:
            interpretation = "deterioration_below_mcid_threshold"
        else:
            interpretation = "no_change"

        # 应答分类
        if mcid_met and abs_change > 0:
            responder_category = "responder"
        elif abs_change > 0:
            responder_category = "partial_responder"
        else:
            responder_category = "non_responder"

        return {
            "first_measurement": round(first_val, 4),
            "last_measurement": round(last_val, 4),
            "absolute_change": round(abs_change, 4),
            "percent_change": round(pct_change, 2),
            "distribution_based_mcid": dist_mcid,
            "mcid_met": mcid_met,
            "mcid_threshold": round(mcid_threshold, 4),
            "mcid_met_method": mcid_met_method,
            "mcid_thresholds_used": thresholds_used,
            "interpretation": interpretation,
            "responder_category": responder_category,
            "baseline_std": round(baseline_std, 4),
            "sample_size": n,
        }

    # ================================================================== #
    # 辅助: 值摘要
    # ================================================================== #

    @staticmethod
    def _summarize_values(values: List[float]) -> Dict[str, Any]:
        """生成值的描述性统计摘要。"""
        n = len(values)
        if n == 0:
            return {"mean": 0.0, "std": 0.0, "n": 0, "min": None, "max": None, "median": None}
        return {
            "mean": round(_safe_mean(values), 4),
            "std": round(_safe_stdev(values), 4),
            "n": n,
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "median": round(statistics.median(values), 4),
            "range": round(max(values) - min(values), 4),
        }

    # ================================================================== #
    # 趋势报告生成
    # ================================================================== #

    def generate_trend_report(
        self,
        patient_id: str,
        all_measurements: List[Dict[str, Any]],
        phases: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        mcid_thresholds: Optional[Dict[str, float]] = None,
        value_key: Optional[str] = None,
        measurement_label: str = "measurement",
    ) -> Dict[str, Any]:
        """
        生成综合性纵向趋势分析报告，适合临床评审。

        整合所有分析方法，输出结构化的 JSON 兼容报告。

        Args:
            patient_id: 患者标识符
            all_measurements: 所有测量记录 (按时间排序)
            phases: 分阶段数据字典, e.g. {"baseline": [...], "intervention": [...]}
            mcid_thresholds: MCID 阈值字典
            value_key: 提取数值的键名
            measurement_label: 测量标签 (如 "knee_flexion", "walking_speed")

        Returns:
            完整趋势分析报告字典
        """
        vk = value_key or self.value_key

        # 更新 patient_id
        self.patient_id = patient_id

        if not all_measurements:
            return {
                "report_type": "longitudinal_trend_analysis",
                "patient_id": patient_id,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "error": "no_measurements",
            }

        # 核心趋势分析
        trend = self.compute_trend(all_measurements, value_key=vk)

        # 变化点检测
        change_points = self.detect_change_points(all_measurements, value_key=vk)

        # 预测 (默认 30 天)
        prediction = self.predict_future_values(all_measurements, days_ahead=30, value_key=vk)

        # 改善率
        improvement_rate = self.compute_improvement_rate(all_measurements, value_key=vk)

        # MCID
        mcid = self.compute_minimal_clinically_important_difference(
            all_measurements, mcid_thresholds=mcid_thresholds, value_key=vk
        )

        # 阶段对比 (如果提供)
        phase_comparison = None
        if phases and isinstance(phases, dict):
            phase_keys = list(phases.keys())
            if len(phase_keys) >= 2:
                phase_comparison = self.compare_phases(
                    phases.get(phase_keys[0], []),
                    phases.get(phase_keys[1], []),
                    value_key=vk,
                )
            elif len(phase_keys) == 1:
                # 自动分割: 前半=基线, 后半=干预
                mid = len(all_measurements) // 2
                if mid >= 2:
                    phase_comparison = self.compare_phases(
                        all_measurements[:mid],
                        all_measurements[mid:],
                        value_key=vk,
                    )
        elif len(all_measurements) >= 4:
            # 自动分割中点
            mid = len(all_measurements) // 2
            if mid >= 2:
                phase_comparison = self.compare_phases(
                    all_measurements[:mid],
                    all_measurements[mid:],
                    value_key=vk,
                )

        # 应答者分类 (使用趋势斜率 vs 0 作为参考)
        responder_status = self.classify_responder_status(
            improvement_rate,
            expected_rate=0.0,  # 默认保守, caller 应指定期望速率
        )

        # 提取数值用于可视化
        timestamps, values = _extract_measurement_time_and_value(all_measurements, value_key=vk)

        # 平滑序列
        smoothed_mavg = moving_average(values, window=3) if len(values) >= 3 else values
        smoothed_exp = exponential_smoothing(values, alpha=0.3) if values else []

        report: Dict[str, Any] = {
            "report_type": "longitudinal_trend_analysis",
            "report_version": "1.0",
            "patient_id": patient_id,
            "measurement_label": measurement_label,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "data_summary": {
                "total_measurements": len(all_measurements),
                "start_date": trend.get("start_date"),
                "end_date": trend.get("end_date"),
                "duration_days": trend.get("duration_days", 0),
                "mean_value": trend.get("mean_value", 0),
                "std_value": trend.get("std_value", 0),
            },
            "trend_analysis": {
                "slope_per_week": trend.get("slope_per_week", 0),
                "direction": trend.get("direction", "stable"),
                "r_squared": trend.get("r_squared", 0),
                "p_value": trend.get("p_value", 1),
                "significance": trend.get("significance", "not_significant"),
                "confidence": trend.get("confidence", "low"),
                "durbin_watson": trend.get("durbin_watson"),
            },
            "change_points": {
                "detected": len(change_points) > 0,
                "count": len(change_points),
                "details": change_points,
            },
            "prediction": {
                "days_ahead": 30,
                "final_predicted_value": prediction["summary"]["final_predicted"],
                "confidence_interval_95": prediction["summary"]["confidence_interval_95"],
                "confidence_level": prediction["summary"]["confidence_level"],
                "daily_predictions": prediction.get("predictions", []),
            },
            "improvement_rate": {
                "value_per_week": improvement_rate,
                "total_change": mcid.get("absolute_change", 0),
                "percent_change": mcid.get("percent_change", 0),
            },
            "responder_analysis": {
                "status": responder_status,
                "mcid_met": mcid.get("mcid_met", False),
                "mcid_threshold": mcid.get("mcid_threshold", 0),
                "mcid_interpretation": mcid.get("interpretation", "unknown"),
                "responder_category": mcid.get("responder_category", "unknown"),
            },
            "phase_comparison": phase_comparison,
            "mcid_analysis": mcid,
            "visualization_data": self.generate_visualization_data(
                all_measurements, value_key=vk, measurement_label=measurement_label
            ),
            "recommendations": self._generate_recommendations(
                trend, improvement_rate, responder_status, mcid
            ),
        }

        return report

    # ================================================================== #
    # Chart.js 可视化数据生成
    # ================================================================== #

    def generate_visualization_data(
        self,
        measurements: List[Dict[str, Any]],
        value_key: Optional[str] = None,
        measurement_label: str = "measurement",
        show_smoothing: bool = True,
        show_trend_line: bool = True,
        show_prediction: bool = True,
        prediction_days: int = 30,
    ) -> Dict[str, Any]:
        """
        生成 Chart.js 兼容的可视化数据结构。

        输出包含 labels (日期标签) 和多个 datasets (原始值、趋势线、
        移动平均、指数平滑、预测区间)，可直接用于 Chart.js 折线图渲染。

        Args:
            measurements: 测量记录列表
            value_key: 提取数值的键名
            measurement_label: 数据集标签前缀
            show_smoothing: 是否包含平滑序列
            show_trend_line: 是否包含回归趋势线
            show_prediction: 是否包含预测区间
            prediction_days: 预测天数

        Returns:
            {labels, datasets: [{label, data, borderColor, ...}]}
        """
        vk = value_key or self.value_key
        timestamps, values = _extract_measurement_time_and_value(measurements, value_key=vk)

        n = len(values)
        if n == 0:
            return {"labels": [], "datasets": []}

        # Labels: 日期字符串
        labels: List[str] = []
        for ts in timestamps:
            labels.append(datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d"))

        datasets: List[Dict[str, Any]] = []

        # 原始数据
        datasets.append({
            "label": measurement_label,
            "data": [round(v, 2) for v in values],
            "borderColor": "rgb(59, 130, 246)",
            "backgroundColor": "rgba(59, 130, 246, 0.1)",
            "fill": False,
            "tension": 0.1,
            "pointRadius": 3,
            "pointBackgroundColor": "rgb(59, 130, 246)",
        })

        # 移动平均
        if show_smoothing and n >= 3:
            mavg = moving_average(values, window=3)
            datasets.append({
                "label": f"{measurement_label} (3-point MA)",
                "data": [round(v, 2) for v in mavg],
                "borderColor": "rgb(16, 185, 129)",
                "backgroundColor": "rgba(16, 185, 129, 0.1)",
                "fill": False,
                "tension": 0.3,
                "borderDash": [5, 3],
                "pointRadius": 0,
            })

        # 指数平滑
        if show_smoothing and n >= 2:
            exp_sm = exponential_smoothing(values, alpha=0.3)
            datasets.append({
                "label": f"{measurement_label} (exp. smoothed)",
                "data": [round(v, 2) for v in exp_sm],
                "borderColor": "rgb(245, 158, 11)",
                "backgroundColor": "rgba(245, 158, 11, 0.1)",
                "fill": False,
                "tension": 0.3,
                "borderDash": [8, 4],
                "pointRadius": 0,
            })

        # 趋势线
        if show_trend_line and n >= 3:
            trend = self.compute_trend(measurements, value_key=vk)
            reg_vals = trend.get("regression_values", [])
            if reg_vals:
                datasets.append({
                    "label": f"{measurement_label} (trend)",
                    "data": [round(v, 2) for v in reg_vals],
                    "borderColor": "rgb(239, 68, 68)",
                    "backgroundColor": "rgba(239, 68, 68, 0.1)",
                    "fill": False,
                    "tension": 0,
                    "borderDash": [10, 5],
                    "pointRadius": 0,
                })

        # 预测区间
        if show_prediction and n >= 2:
            pred = self.predict_future_values(measurements, days_ahead=prediction_days, value_key=vk)
            predictions_list = pred.get("predictions", [])

            if predictions_list:
                # 预测标签
                t0 = timestamps[-1] if timestamps else 0
                pred_labels: List[str] = []
                for p in predictions_list:
                    ts_pred = t0 + p["day_offset"] * 86400
                    pred_labels.append(
                        datetime.fromtimestamp(ts_pred, tz=timezone.utc).strftime("%Y-%m-%d")
                    )

                # 空白占位 (历史部分用 None 以跳过)
                history_placeholder = [None] * n

                # 预测值线
                pred_data = history_placeholder + [
                    round(p["predicted_combined"], 2) for p in predictions_list
                ]
                datasets.append({
                    "label": f"{measurement_label} (prediction)",
                    "data": pred_data,
                    "borderColor": "rgb(168, 85, 247)",
                    "backgroundColor": "rgba(168, 85, 247, 0.1)",
                    "fill": False,
                    "tension": 0.2,
                    "borderDash": [4, 4],
                    "pointRadius": 2,
                    "pointBackgroundColor": "rgb(168, 85, 247)",
                })

                # 置信上限
                ci_upper_data = history_placeholder + [
                    round(p["ci_upper"], 2) for p in predictions_list
                ]
                datasets.append({
                    "label": f"{measurement_label} (95% CI upper)",
                    "data": ci_upper_data,
                    "borderColor": "rgba(168, 85, 247, 0.3)",
                    "backgroundColor": "transparent",
                    "fill": False,
                    "tension": 0.2,
                    "borderDash": [2, 4],
                    "pointRadius": 0,
                })

                # 置信下限
                ci_lower_data = history_placeholder + [
                    round(p["ci_lower"], 2) for p in predictions_list
                ]
                datasets.append({
                    "label": f"{measurement_label} (95% CI lower)",
                    "data": ci_lower_data,
                    "borderColor": "rgba(168, 85, 247, 0.3)",
                    "backgroundColor": "transparent",
                    "fill": False,
                    "tension": 0.2,
                    "borderDash": [2, 4],
                    "pointRadius": 0,
                })

                # 更新 labels 以包含预测日期
                labels = labels + pred_labels

        # 变化点标记 (如果有)
        if n >= 3:
            cp_list = self.detect_change_points(measurements, value_key=vk)
            if cp_list:
                cp_indices = [cp["index"] for cp in cp_list if cp["index"] < n]
                if cp_indices:
                    cp_data: List[Optional[float]] = [None] * n
                    for idx in cp_indices:
                        if idx < n:
                            cp_data[idx] = round(values[idx], 2)
                    datasets.append({
                        "label": "Change Points",
                        "data": cp_data,
                        "borderColor": "rgb(220, 38, 38)",
                        "backgroundColor": "rgba(220, 38, 38, 0.8)",
                        "fill": False,
                        "showLine": False,
                        "pointRadius": 6,
                        "pointStyle": "crossRot",
                        "pointBackgroundColor": "rgb(220, 38, 38)",
                    })

        return {
            "labels": labels,
            "datasets": datasets,
        }

    # ================================================================== #
    # CUSUM 可视化数据
    # ================================================================== #

    def generate_cusum_visualization_data(
        self,
        measurements: List[Dict[str, Any]],
        value_key: Optional[str] = None,
        decision_interval: float = 4.0,
        drift: float = 0.5,
    ) -> Dict[str, Any]:
        """
        生成 CUSUM 控制图的 Chart.js 可视化数据结构。

        Args:
            measurements: 测量记录列表
            value_key: 提取数值的键名
            decision_interval: CUSUM 决策区间 H
            drift: CUSUM 漂移参数 k

        Returns:
            {labels, datasets: [C+, C-, threshold]}
        """
        vk = value_key or self.value_key
        timestamps, values = _extract_measurement_time_and_value(measurements, value_key=vk)

        cusum_result = cusum_change_detection(
            values,
            decision_interval=decision_interval,
            drift=drift,
        )

        labels: List[str] = []
        for ts in timestamps:
            labels.append(datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d"))

        h = cusum_result.get("decision_interval", 0)

        datasets: List[Dict[str, Any]] = []

        # C+ 序列
        c_pos = cusum_result.get("cusum_positive", [])
        if c_pos:
            datasets.append({
                "label": "CUSUM C+ (upward)",
                "data": [round(v, 4) for v in c_pos],
                "borderColor": "rgb(34, 197, 94)",
                "backgroundColor": "rgba(34, 197, 94, 0.1)",
                "fill": False,
                "tension": 0.1,
                "pointRadius": 0,
            })

        # C- 序列
        c_neg = cusum_result.get("cusum_negative", [])
        if c_neg:
            datasets.append({
                "label": "CUSUM C- (downward)",
                "data": [round(v, 4) for v in c_neg],
                "borderColor": "rgb(239, 68, 68)",
                "backgroundColor": "rgba(239, 68, 68, 0.1)",
                "fill": False,
                "tension": 0.1,
                "pointRadius": 0,
            })

        # 决策区间阈值线
        n = len(values)
        if n > 0:
            datasets.append({
                "label": f"Threshold (H={round(h, 2)})",
                "data": [round(h, 4)] * n,
                "borderColor": "rgba(100, 100, 100, 0.5)",
                "backgroundColor": "transparent",
                "fill": False,
                "borderDash": [5, 5],
                "pointRadius": 0,
            })

        return {
            "labels": labels,
            "datasets": datasets,
            "cusum_metadata": {
                "reference_mean": cusum_result.get("reference_mean", 0),
                "decision_interval": round(h, 4),
                "drift_parameter": cusum_result.get("drift_parameter", 0),
                "change_points": cusum_result.get("change_points", []),
            },
        }

    # ================================================================== #
    # 推荐生成
    # ================================================================== #

    @staticmethod
    def _generate_recommendations(
        trend: Dict[str, Any],
        improvement_rate: float,
        responder_status: str,
        mcid: Dict[str, Any],
    ) -> List[str]:
        """基于分析结果生成临床建议。"""
        recommendations: List[str] = []

        direction = trend.get("direction", "stable")
        significance = trend.get("significance", "not_significant")
        r2 = trend.get("r_squared", 0)

        if direction == "improving" and significance in ("significant", "highly_significant"):
            recommendations.append(
                "持续改善趋势显著，建议维持当前康复方案并每 2 周复查"
            )
        elif direction == "declining" and significance in ("significant", "highly_significant"):
            recommendations.append(
                "检测到显著恶化趋势，建议详细评估并考虑调整治疗方案"
            )
        elif direction == "stable":
            if r2 > 0.5:
                recommendations.append(
                    "趋势平稳但变异较大，建议增加测量频率以更好地监测变化"
                )
            else:
                recommendations.append(
                    "趋势不显著，建议继续监测并考虑优化康复目标"
                )

        # 应答者相关建议
        if responder_status == "super-responder":
            recommendations.append(
                "患者对治疗响应极佳 (超应答者)，可考虑提前进入下一阶段康复"
            )
        elif responder_status == "slow-responder":
            recommendations.append(
                "改善速度低于预期，建议评估治疗依从性并考虑辅助干预"
            )
        elif responder_status == "non-responder":
            recommendations.append(
                "未观察到明确改善，建议全面复评、调整康复目标或考虑替代疗法"
            )

        # MCID 相关建议
        if mcid.get("mcid_met", False):
            recommendations.append("已超过最小临床重要差异阈值，改善具有临床意义")
        else:
            recommendations.append(
                "尚未达到 MCID 阈值，建议设定近期可达目标以维持动力"
            )

        # 数据质量建议
        n = trend.get("sample_size", 0)
        if n < 5:
            recommendations.append(
                f"当前仅有 {n} 条记录，建议增加测量频率以获得更可靠的趋势估计"
            )

        # 自相关警告
        dw = trend.get("durbin_watson")
        if dw is not None and (dw < 1.0 or dw > 3.0):
            recommendations.append(
                "残差存在显著自相关，趋势解释需谨慎 (考虑使用 ARIMA 等高级模型)"
            )

        return recommendations

    # ================================================================== #
    # 便捷/适配方法 — 供 web_app 和 rehab_socketio 调用
    # ================================================================== #

    def analyze(
        self,
        patient_id: str,
        metric: str = "all",
        time_range_days: Optional[int] = None,
    ) -> Dict[str, Any]:
        """适配方法：对患者指定指标执行趋势分析。

        供 web_app.py 的 /api/rehab/trend_analysis 端点和
        rehab_socketio.py 的 rehab_request_trend_analysis 事件调用。
        """
        self.patient_id = patient_id
        result: Dict[str, Any] = {
            "patient_id": patient_id,
            "metric": metric,
            "time_range_days": time_range_days,
            "analysis": {},
        }

        # 从 MemorySystem 加载历史测量数据
        all_measurements: List[Dict[str, Any]] = []
        if self.memory_system:
            try:
                all_measurements = self.memory_system.get_rehab_measurements(
                    patient_id, limit=500
                )
            except Exception:
                pass

        if not all_measurements:
            result["analysis"] = {
                "status": "no_data",
                "message": "未找到该患者的测量数据",
            }
            return result

        # 按时间范围过滤
        import datetime as _dt_module
        if time_range_days:
            cutoff = _dt_module.datetime.now(_dt_module.timezone.utc) - _dt_module.timedelta(days=time_range_days)
            all_measurements = [
                m for m in all_measurements
                if _dt_module.datetime.fromisoformat(m.get("timestamp_utc", "").replace("Z", "+00:00")) >= cutoff
            ]

        if metric == "all":
            metrics_set = set()
            for m in all_measurements:
                jn = m.get("joint_name", "")
                if jn:
                    metrics_set.add(jn)
            for m_name in sorted(metrics_set):
                values = [
                    m.get("angle") or m.get("value")
                    for m in all_measurements
                    if m.get("joint_name") == m_name and (m.get("angle") or m.get("value")) is not None
                ]
                if len(values) >= self.min_data_points:
                    trend = self.compute_trend(values)
                    result["analysis"][m_name] = {
                        "values": values,
                        "trend_direction": trend.get("direction", "stable"),
                        "slope_per_week": trend.get("slope_per_week", 0.0),
                        "r_squared": trend.get("r_squared", 0.0),
                        "significance": trend.get("significance", "not_significant"),
                    }
        else:
            values = [
                m.get("angle") or m.get("value")
                for m in all_measurements
                if m.get("joint_name") == metric and (m.get("angle") or m.get("value")) is not None
            ]
            if len(values) >= self.min_data_points:
                trend = self.compute_trend(values)
                result["analysis"][metric] = {
                    "values": values,
                    "trend_direction": trend.get("direction", "stable"),
                    "slope_per_week": trend.get("slope_per_week", 0.0),
                    "r_squared": trend.get("r_squared", 0.0),
                    "significance": trend.get("significance", "not_significant"),
                }

        # 整体趋势判定
        analyses = result.get("analysis", {})
        improving = sum(1 for a in analyses.values() if isinstance(a, dict) and a.get("trend_direction") == "improving")
        declining = sum(1 for a in analyses.values() if isinstance(a, dict) and a.get("trend_direction") == "declining")
        result["overall_trend"] = "improving" if improving > declining else "declining" if declining > improving else "stable"
        result["total_measurements"] = len(all_measurements)
        return result


# ============================================================================ #
# 便捷函数
# ============================================================================ #


def quick_trend_analysis(
    measurements: List[Dict[str, Any]],
    patient_id: str = "",
    value_key: str = "value",
    measurement_label: str = "measurement",
) -> Dict[str, Any]:
    """
    快捷趋势分析 — 一行调用完成全部分析并生成报告。

    Args:
        measurements: 测量记录列表
        patient_id: 患者标识符
        value_key: 提取数值的键名
        measurement_label: 测量标签

    Returns:
        完整趋势报告字典
    """
    analyzer = TrendAnalyzer(memory_system=None, settings=None, patient_id=patient_id, value_key=value_key)
    return analyzer.generate_trend_report(
        patient_id=patient_id,
        all_measurements=measurements,
        value_key=value_key,
        measurement_label=measurement_label,
    )


def extract_trend_summary_for_rehab_agent(
    trend_report: Dict[str, Any],
) -> Dict[str, Any]:
    """
    从完整趋势报告中提取康复评估智能体所需的精简摘要。

    Args:
        trend_report: generate_trend_report() 的返回

    Returns:
        精简的趋势信息字典
    """
    ta = trend_report.get("trend_analysis", {})
    ra = trend_report.get("responder_analysis", {})
    ir = trend_report.get("improvement_rate", {})
    pr = trend_report.get("prediction", {})
    ds = trend_report.get("data_summary", {})

    return {
        "trend_direction": ta.get("direction", "stable"),
        "slope_per_week": ta.get("slope_per_week", 0.0),
        "r_squared": ta.get("r_squared", 0.0),
        "trend_significance": ta.get("significance", "not_significant"),
        "trend_confidence": ta.get("confidence", "low"),
        "improvement_rate_per_week": ir.get("value_per_week", 0.0),
        "total_change": ir.get("total_change", 0.0),
        "percent_change": ir.get("percent_change", 0.0),
        "responder_status": ra.get("status", "unknown"),
        "mcid_met": ra.get("mcid_met", False),
        "responder_category": ra.get("responder_category", "unknown"),
        "predicted_value_30day": pr.get("final_predicted_value", None),
        "prediction_confidence": pr.get("confidence_level", "low"),
        "total_measurements": ds.get("total_measurements", 0),
        "duration_days": ds.get("duration_days", 0),
        "mean_value": ds.get("mean_value", 0.0),
        "recommendations": trend_report.get("recommendations", []),
    }

    return result
