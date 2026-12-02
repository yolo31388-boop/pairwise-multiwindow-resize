"""分屏多窗口尺寸变化：六项修复的确定性可执行行为模型。

题目把一类 Android 分屏 / 多窗口缺陷压缩成 15 个入口。六个领域修复分别对应
题面给出的六条修复方针，每个场景都在同一组确定性几何上同时给出
“修复后的正确行为”与“修复前朴素实现”的对照证据：

1. :func:`mwv_usable_height`   布局按可用高度：内容视口 = 窗口真实 bounds
                                − 派发给该窗口的 insets − 固定底栏高度；
                                列表滚动到末尾时最后一项完整可见、不被底栏遮挡。
2. :func:`mwv_form_retain`      表单按状态保留：分屏/全屏来回切换触发配置变更、
                                Activity 重建时，表单状态由应用级 FormKeeper
                                （ViewModel + SavedStateHandle 的等价模型）保留，
                                新页面从保留状态重新水合；另做 bundle 往返验证。
3. :func:`mwv_ime_inset`        键盘按可见区域避让：IME 矩形与窗口 bounds 求交，
                                按真正可见的条带计算 inset 与 caret 滚动量；
                                绝不把整屏 IME 高度原样平移到分屏窗口上。
4. :func:`mwv_singleton_scope`   单例按窗口隔离：播放器注册表以窗口实例 id 为
                                作用域键，两个分屏窗口各持独立 Player，
                                一边暂停另一边继续播放；窗口内重复获取仍是同一实例。
5. :func:`mwv_frame_merge`      重算按帧合并：拖拽分割线产生的连续 resize 在同一
                                帧内只保留最新 bounds，每帧至多触发一次布局重算，
                                对照“每事件重算”的掉帧情况。
6. :func:`mwv_safe_area`        导航按安全区排版：应用顶栏/底栏落在系统安全区之内，
                                分屏时 insets 按窗口派发（上窗取状态栏、下窗取导航栏），
                                三种导航模式（三键/手势/分屏）均无重叠。

九个基础设施入口把上述机制组装成一条确定性流水线：
``load -> build -> render -> validate / metrics / audit / fallback /
determinism / replay``。

约定：

* 纯标准库；不读取墙钟、不依赖随机源（``seed`` 只用于场景标识与确定性参数），
  同输入两次构造的结果可逐字节比较。
* 所有入口都接受契约测试的 ``fn(1)`` 调用，返回 JSON 安全的 dict 且带 ``ok`` 键。
* 输入宽松：标量 seed、配置 Mapping、JSON 字符串、事件序列都不会抛异常，
  非法几何会被钳制到合法范围。
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Mapping, Sequence

__all__ = [
    "mwv_usable_height",
    "mwv_form_retain",
    "mwv_ime_inset",
    "mwv_singleton_scope",
    "mwv_frame_merge",
    "mwv_safe_area",
    "load_multiwindow",
    "build_multiwindow",
    "render_multiwindow",
    "validate_multiwindow",
    "metrics_multiwindow",
    "audit_multiwindow",
    "fallback_multiwindow",
    "determinism_multiwindow",
    "replay_multiwindow",
]

_EPS = 1e-9

# --------------------------------------------------------------------------- #
#  canonical device / geometry（单位为 px，density=3 时 1dp=3px）
# --------------------------------------------------------------------------- #

SCREEN_WIDTH = 1080.0
SCREEN_HEIGHT = 2400.0
DENSITY = 3.0
STATUS_BAR_INSET_TOP = 72.0        # 24dp 状态栏
NAV_BAR_INSET_BOTTOM = 144.0        # 48dp 三键导航栏
GESTURE_NAV_INSET_BOTTOM = 48.0    # 16dp 手势导航安全区
APP_TOP_BAR_HEIGHT = 168.0          # 56dp 应用顶栏
APP_BOTTOM_NAV_HEIGHT = 132.0        # 44dp 应用底部导航
DIVIDER_HEIGHT = 48.0               # 16dp 分割线
SPLIT_RATIO = 0.5

FRAME_BUDGET_MS = 16.6667           # 60fps 一帧预算
LAYOUT_BASE_COST_MS = 1.5          # 一次布局重算的固定开销
LAYOUT_COST_PER_ITEM_MS = 0.05      # 每个列表行的布局开销


# --------------------------------------------------------------------------- #
#  宽松输入与几何原语
# --------------------------------------------------------------------------- #


def _num(value: Any, default: float = 0.0) -> float:
    """尽力把任意输入转成有限 float；失败返回 default。"""
    if isinstance(value, bool) or value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _first(data: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def make_rect(left: Any, top: Any, right: Any, bottom: Any) -> dict[str, float]:
    """构造规范化矩形（自动修正反向边）。"""
    l = _num(left, 0.0)
    t = _num(top, 0.0)
    r = _num(right, l)
    b = _num(bottom, t)
    if r < l:
        r = l
    if b < t:
        b = t
    return {
        "left": l,
        "top": t,
        "right": r,
        "bottom": b,
        "width": r - l,
        "height": b - t,
    }


def rect_of(value: Any, default: Mapping[str, float] | None = None) -> dict[str, float]:
    """把 Mapping / 序列 / 标量宽松归一化为矩形。

    支持 ``{left,top,right,bottom}``、``{x,y,width,height}``、
    ``[l,t,r,b]``、``[l,t,w,h]``（四元组按边解释）以及单个高度标量
    （解释为 ``{0,0,width=default.width,height=value}``）。
    """
    base = dict(default) if default is not None else make_rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT)

    if isinstance(value, Mapping):
        left = _num(_first(value, ("left", "x", "l"), base["left"]))
        top = _num(_first(value, ("top", "y", "t"), base["top"]))
        width = _first(value, ("width", "w"), None)
        height = _first(value, ("height", "h"), None)
        right_v = _first(value, ("right", "x2", "r"), None)
        bottom_v = _first(value, ("bottom", "y2", "b"), None)
        if width is not None:
            right = left + max(0.0, _num(width, 0.0))
        elif right_v is not None:
            right = _num(right_v, base["right"])
        else:
            right = base["right"]
        if height is not None:
            bottom = top + max(0.0, _num(height, 0.0))
        elif bottom_v is not None:
            bottom = _num(bottom_v, base["bottom"])
        else:
            bottom = base["bottom"]
        return make_rect(left, top, right, bottom)

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        seq = list(value)
        if len(seq) >= 4:
            # 约定四元组为 [left, top, right, bottom]
            return make_rect(seq[0], seq[1], seq[2], seq[3])
        if len(seq) == 2:
            return make_rect(base["left"], seq[0], base["right"], seq[1])
        return make_rect(seq[0] if seq else base["left"],
                         seq[1] if len(seq) > 1 else base["top"],
                         seq[2] if len(seq) > 2 else base["right"],
                         seq[3] if len(seq) > 3 else base["bottom"])

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return make_rect(base["left"], base["top"], base["right"], _num(value, base["height"]))

    return make_rect(base["left"], base["top"], base["right"], base["bottom"])


def make_insets(top: Any = 0.0, right: Any = 0.0, bottom: Any = 0.0,
                left: Any = 0.0) -> dict[str, float]:
    return {
        "top": max(0.0, _num(top, 0.0)),
        "right": max(0.0, _num(right, 0.0)),
        "bottom": max(0.0, _num(bottom, 0.0)),
        "left": max(0.0, _num(left, 0.0)),
        "vertical": max(0.0, _num(top, 0.0)) + max(0.0, _num(bottom, 0.0)),
        "horizontal": max(0.0, _num(left, 0.0)) + max(0.0, _num(right, 0.0)),
    }


def insets_of(value: Any, default: Mapping[str, float] | None = None) -> dict[str, float]:
    base = dict(default) if default is not None else make_insets()
    if isinstance(value, Mapping):
        return make_insets(
            _first(value, ("top", "status_bar", "status"), base["top"]),
            _first(value, ("right",), base["right"]),
            _first(value, ("bottom", "nav_bar", "navigation", "ime"), base["bottom"]),
            _first(value, ("left",), base["left"]),
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        seq = list(value)
        # 统一按 (top, right, bottom, left) CSS 顺序
        return make_insets(
            seq[0] if len(seq) > 0 else base["top"],
            seq[1] if len(seq) > 1 else base["right"],
            seq[2] if len(seq) > 2 else base["bottom"],
            seq[3] if len(seq) > 3 else base["left"],
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = _num(value, 0.0)
        return make_insets(top=v, bottom=v)
    return make_insets(base["top"], base["right"], base["bottom"], base["left"])


def overlap_rect(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float] | None:
    """两个矩形的交集；无交集返回 None。"""
    left = max(a["left"], b["left"])
    top = max(a["top"], b["top"])
    right = min(a["right"], b["right"])
    bottom = min(a["bottom"], b["bottom"])
    if right <= left + _EPS or bottom <= top + _EPS:
        return None
    return make_rect(left, top, right, bottom)


def overlap_height(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    ov = overlap_rect(a, b)
    return ov["height"] if ov is not None else 0.0


def split_panes(screen_w: Any = SCREEN_WIDTH, screen_h: Any = SCREEN_HEIGHT,
                ratio: Any = SPLIT_RATIO, divider_h: Any = DIVIDER_HEIGHT) -> dict[str, dict[str, float]]:
    """按分割比例生成上/下窗格与分割线矩形（屏幕坐标）。"""
    w = max(1.0, _num(screen_w, SCREEN_WIDTH))
    h = max(1.0, _num(screen_h, SCREEN_HEIGHT))
    r = min(1.0, max(0.0, _num(ratio, SPLIT_RATIO)))
    dh = max(0.0, _num(divider_h, DIVIDER_HEIGHT))
    center = h * r
    divider_top = center - dh / 2.0
    divider_bottom = center + dh / 2.0
    return {
        "screen": make_rect(0, 0, w, h),
        "divider": make_rect(0, divider_top, w, divider_bottom),
        "top": make_rect(0, 0, w, divider_top),
        "bottom": make_rect(0, divider_bottom, w, h),
        "center_y": center,
    }


def dispatch_insets(mode: str, panes: Mapping[str, Any],
                    status_top: Any = STATUS_BAR_INSET_TOP,
                    nav_bottom: Any = NAV_BAR_INSET_BOTTOM) -> dict[str, Any]:
    """多窗口 inset 按窗口派发：全屏拿状态栏+导航栏；分屏上窗只拿状态栏、
    下窗只拿导航栏（系统栏位于屏幕两端，不跨窗派发）。"""
    status = max(0.0, _num(status_top, STATUS_BAR_INSET_TOP))
    nav = max(0.0, _num(nav_bottom, NAV_BAR_INSET_BOTTOM))
    if mode == "fullscreen":
        return {
            "mode": mode,
            "window": panes["screen"],
            "insets": make_insets(top=status, bottom=nav),
        }
    return {
        "mode": mode,
        "top": {"window": panes["top"], "insets": make_insets(top=status, bottom=0.0)},
        "bottom": {"window": panes["bottom"], "insets": make_insets(top=0.0, bottom=nav)},
    }


def layout_available(window: Any, insets: Any, *,
                     top_bar_h: Any = 0.0, bottom_nav_h: Any = 0.0) -> dict[str, Any]:
    """修复后的核心布局：所有帧都从窗口真实 bounds 与该窗口的 insets 推导。

    返回安全区、顶栏、底栏与内容视口矩形（屏幕坐标）及可用高度。
    """
    win = rect_of(window)
    ins = insets_of(insets)
    top_bar_hv = max(0.0, _num(top_bar_h, 0.0))
    nav_hv = max(0.0, _num(bottom_nav_h, 0.0))

    safe_left = win["left"] + ins["left"]
    safe_right = win["right"] - ins["right"]
    safe_top = win["top"] + ins["top"]
    safe_bottom = win["bottom"] - ins["bottom"]
    if safe_bottom < safe_top:
        safe_bottom = safe_top

    top_bar = (
        make_rect(safe_left, safe_top, safe_right, safe_top + top_bar_hv)
        if top_bar_hv > 0 else None
    )
    bottom_nav = (
        make_rect(safe_left, safe_bottom - nav_hv, safe_right, safe_bottom)
        if nav_hv > 0 else None
    )
    content_top = safe_top + top_bar_hv
    content_bottom = safe_bottom - nav_hv
    if content_bottom < content_top:
        content_bottom = content_top
    viewport = make_rect(safe_left, content_top, safe_right, content_bottom)

    return {
        "window": win,
        "insets": ins,
        "safe_rect": make_rect(safe_left, safe_top, safe_right, safe_bottom),
        "top_bar": top_bar,
        "bottom_nav": bottom_nav,
        "viewport": viewport,
        "usable_height": viewport["height"],
        "available_height": viewport["height"],
        "content_top": content_top,
        "content_bottom": content_bottom,
    }


def layout_list(*, viewport_height: Any, item_count: Any, item_height: Any, gap: Any = 0.0,
                pad_top: Any = 0.0, pad_bottom: Any = 0.0, scroll: Any = None) -> dict[str, Any]:
    """确定性列表布局与滚动范围计算（坐标为视口相对坐标）。"""
    vh = max(0.0, _num(viewport_height, 0.0))
    n = max(0, int(_num(item_count, 0)))
    ih = max(0.0, _num(item_height, 0.0))
    gapv = max(0.0, _num(gap, 0.0))
    pt = max(0.0, _num(pad_top, 0.0))
    pb = max(0.0, _num(pad_bottom, 0.0))

    block_height = n * ih + max(0, n - 1) * gapv
    content_height = pt + block_height + pb
    max_scroll = max(0.0, content_height - vh)
    if scroll is None:
        scroll_value = max_scroll  # 滚动到末尾
    else:
        scroll_value = min(max(0.0, _num(scroll, 0.0)), max_scroll)

    items: list[dict[str, Any]] = []
    for i in range(n):
        content_top = pt + i * (ih + gapv)
        content_bottom = content_top + ih
        vp_top = content_top - scroll_value
        vp_bottom = content_bottom - scroll_value
        items.append({
            "index": i,
            "content_top": content_top,
            "content_bottom": content_bottom,
            "viewport_top": vp_top,
            "viewport_bottom": vp_bottom,
            "visible": vp_bottom >= -_EPS and vp_top <= vh + _EPS,
            "fully_visible": vp_top >= -_EPS and vp_bottom <= vh + _EPS,
        })
    return {
        "item_count": n,
        "item_height": ih,
        "gap": gapv,
        "pad_top": pt,
        "pad_bottom": pb,
        "items_block_height": block_height,
        "content_height": content_height,
        "viewport_height": vh,
        "max_scroll": max_scroll,
        "scroll": scroll_value,
        "items": items,
        "last_item": items[-1] if items else None,
    }


def _config_from_seed(seed: Any, kwargs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """把位置 seed 与关键字参数合并成配置 dict（Mapping seed 即配置）。"""
    cfg: dict[str, Any] = {}
    if isinstance(seed, Mapping):
        cfg.update(dict(seed))
    elif seed is not None:
        cfg["seed"] = seed
    if kwargs:
        for key, value in kwargs.items():
            if key == "config" and isinstance(value, Mapping):
                cfg.update(dict(value))
            else:
                cfg[key] = value
    return cfg


def _with_defaults(defaults: Mapping[str, Any], cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(dict(defaults))
    if cfg:
        for key, value in cfg.items():
            if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
                merged[key].update(copy.deepcopy(dict(value)))
            else:
                merged[key] = copy.deepcopy(value)
    return merged


def _alias_config(defaults: Mapping[str, Any], cfg: Mapping[str, Any] | None,
                  aliases: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """合并默认值后，把调用方常见的别名键映射到规范键（规范键显式给出时优先）。"""
    merged = _with_defaults(defaults, cfg)
    if isinstance(cfg, Mapping):
        for canonical, alias_keys in aliases.items():
            if canonical in cfg and cfg[canonical] is not None:
                continue
            for alias in alias_keys:
                if alias in cfg and cfg[alias] is not None:
                    merged[canonical] = copy.deepcopy(cfg[alias])
                    break
    return merged


_GEOM_ALIASES: dict[str, tuple[str, ...]] = {
    "screen_width": ("width", "W", "w", "viewport_width"),
    "screen_height": ("height", "H", "h", "viewport_height", "window_height"),
    "ratio": ("split_ratio", "split", "ratio", "split_proportion"),
    "divider_height": ("divider", "divider_thickness"),
    "status_inset_top": ("status_inset", "top_inset", "status_bar_height", "status_bar"),
    "nav_inset_bottom": ("nav_inset", "bottom_inset", "safe_bottom", "navigation_bar_height"),
}


def _normalize_form_fields(raw: Any) -> list[dict[str, str]]:
    """把多种 fields 输入（dict / 序列 / 标准字段列表）归一化为字段规格列表。"""
    if isinstance(raw, Mapping):
        return [{"name": str(k), "label": str(k), "value": str(v)} for k, v in raw.items()]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        fields: list[dict[str, str]] = []
        for item in raw:
            if isinstance(item, Mapping):
                name = str(item.get("name") or item.get("field") or item.get("key") or "")
                fields.append({
                    "name": name,
                    "label": str(item.get("label") or name),
                    "value": str(item.get("value") or item.get("default") or ""),
                })
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)) and len(item) >= 2:
                fields.append({"name": str(item[0]), "label": str(item[0]), "value": str(item[1])})
            elif item is not None:
                fields.append({"name": str(item), "label": str(item), "value": ""})
        return fields
    return [dict(f) for f in DEFAULT_FORM_FIELDS]


def _ok(result: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    out = dict(result)
    out["ok"] = bool(out.get("ok", False))
    for key, value in extra.items():
        out.setdefault(key, value)
    return out


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      default=lambda o: repr(o))


# --------------------------------------------------------------------------- #
#  修复 1：布局按可用高度
# --------------------------------------------------------------------------- #

USABLE_DEFAULTS: dict[str, Any] = {
    "screen_width": SCREEN_WIDTH,
    "screen_height": SCREEN_HEIGHT,
    "ratio": SPLIT_RATIO,
    "divider_height": DIVIDER_HEIGHT,
    "nav_inset_bottom": NAV_BAR_INSET_BOTTOM,
    "app_bottom_nav_height": APP_BOTTOM_NAV_HEIGHT,
    "status_inset_top": STATUS_BAR_INSET_TOP,
    "item_count": 20,
    "item_height": 96.0,
    "item_gap": 8.0,
    "list_pad_bottom": 24.0,
}


def _usable_height_scenario(cfg: Mapping[str, Any]) -> dict[str, Any]:
    c = _alias_config(USABLE_DEFAULTS, cfg, {
        **_GEOM_ALIASES,
        "app_bottom_nav_height": ("bottom_nav_height", "nav_height", "app_nav_height",
                                  "bottom_bar_height", "tab_bar_height"),
        "item_count": ("items", "count", "list_items", "rows"),
        "item_height": ("row_height", "item_h", "row_height_px"),
        "item_gap": ("gap", "spacing", "item_spacing"),
        "list_pad_bottom": ("bottom_padding", "pad_bottom", "content_padding_bottom"),
    })
    panes = split_panes(c["screen_width"], c["screen_height"], c["ratio"], c["divider_height"])
    bottom_win = panes["bottom"]
    system_nav = make_rect(0, c["screen_height"] - c["nav_inset_bottom"],
                           c["screen_width"], c["screen_height"])

    # ---- 修复后：按可用高度布局（减去该窗口的底部 inset 与应用底栏）----
    fixed = layout_available(
        bottom_win,
        make_insets(top=0.0, bottom=c["nav_inset_bottom"]),
        bottom_nav_h=c["app_bottom_nav_height"],
    )
    fixed_list = layout_list(
        viewport_height=fixed["usable_height"],
        item_count=c["item_count"],
        item_height=c["item_height"],
        gap=c["item_gap"],
        pad_bottom=c["list_pad_bottom"],
        scroll=None,  # 滚到末尾
    )
    last = fixed_list["last_item"]
    assert last is not None
    last_screen_fixed = make_rect(
        fixed["viewport"]["left"],
        fixed["viewport"]["top"] + last["viewport_top"],
        fixed["viewport"]["right"],
        fixed["viewport"]["top"] + last["viewport_bottom"],
    )
    nav_rect_fixed = fixed["bottom_nav"]
    fixed_overlap_nav = overlap_height(last_screen_fixed, nav_rect_fixed) if nav_rect_fixed else 0.0
    fixed_clearance = (nav_rect_fixed["top"] - last_screen_fixed["bottom"]) if nav_rect_fixed else 0.0
    fixed_nav_system_overlap = overlap_height(nav_rect_fixed, system_nav) if nav_rect_fixed else 0.0

    # 上窗只派发状态栏 inset：可用高度同样按真实几何计算
    top_fixed = layout_available(
        panes["top"], make_insets(top=c["status_inset_top"], bottom=0.0)
    )

    # ---- 修复前朴素实现：列表 match_parent 占满窗口，底栏悬浮贴窗口底边，
    #      不扣 inset、不扣底栏高度，列表也没有底部 padding ----
    naive_viewport_h = bottom_win["height"]
    naive_nav = make_rect(bottom_win["left"],
                          bottom_win["bottom"] - c["app_bottom_nav_height"],
                          bottom_win["right"], bottom_win["bottom"])
    naive_list = layout_list(
        viewport_height=naive_viewport_h,
        item_count=c["item_count"],
        item_height=c["item_height"],
        gap=c["item_gap"],
        pad_bottom=0.0,
        scroll=None,
    )
    nlast = naive_list["last_item"]
    assert nlast is not None
    last_screen_naive = make_rect(
        bottom_win["left"],
        bottom_win["top"] + nlast["viewport_top"],
        bottom_win["right"],
        bottom_win["top"] + nlast["viewport_bottom"],
    )
    naive_overlap_nav = overlap_height(last_screen_naive, naive_nav)
    naive_nav_system_overlap = overlap_height(naive_nav, system_nav)
    last_item_height = c["item_height"]
    naive_last_fully_covered = naive_overlap_nav >= last_item_height - _EPS

    # ``ok`` 表示修复后的布局在当前几何上正确：视口为正、末项滚到末尾后
    # 完整可见、与底栏/系统栏零重叠、保留底部留白。朴素实现的失败对照见
    # ``naive`` 与 ``proof``；canonical 夹具的强对照见 canonical_fixture_strong。
    ok = bool(
        fixed["usable_height"] > 0
        and last["fully_visible"]
        and fixed_overlap_nav <= _EPS
        and fixed_clearance >= c["list_pad_bottom"] - _EPS
        and fixed_nav_system_overlap <= _EPS
    )
    canonical_strong = bool(
        ok
        and naive_last_fully_covered
        and naive_overlap_nav > 0
        and naive_nav_system_overlap > 0
        and abs(fixed["usable_height"] - 900.0) <= _EPS
        and abs(naive_overlap_nav - 96.0) <= _EPS
    )

    return {
        "ok": ok,
        "fix": "usable_height",
        "mechanism": (
            "content viewport height = real window bounds height minus the insets "
            "dispatched to that window and the fixed bottom navigation height; the "
            "list scroll range is computed against that viewport so the last item "
            "can scroll clear of the navigation"
        ),
        "device": {"width": c["screen_width"], "height": c["screen_height"], "density": DENSITY},
        "split": {"ratio": c["ratio"], "divider": panes["divider"],
                  "top_window": panes["top"], "bottom_window": bottom_win},
        "window": bottom_win,
        "insets": {"top": 0.0, "bottom": c["nav_inset_bottom"]},
        "formula": "usable_height = window.height - insets.bottom - app_bottom_nav_height",
        "usable_height": fixed["usable_height"],
        "available_height": fixed["usable_height"],
        "window_height": bottom_win["height"],
        "inset_bottom": c["nav_inset_bottom"],
        "app_bottom_nav_height": c["app_bottom_nav_height"],
        "content_viewport": fixed["viewport"],
        "app_bottom_nav_rect": nav_rect_fixed,
        "system_nav_rect": system_nav,
        "top_pane_usable_height": top_fixed["usable_height"],
        "top_pane_viewport": top_fixed["viewport"],
        "list": {
            "item_count": c["item_count"],
            "items_block_height": fixed_list["items_block_height"],
            "content_height": fixed_list["content_height"],
            "max_scroll": fixed_list["max_scroll"],
            "scroll_to_end": fixed_list["scroll"],
            "last_item": fixed_list["last_item"],
        },
        "last_item_fixed": {
            "rect_screen": last_screen_fixed,
            "fully_visible": last["fully_visible"],
            "overlap_nav_px": fixed_overlap_nav,
            "clearance_to_nav_px": fixed_clearance,
        },
        "fixed": {
            "last_item_visible": bool(last["fully_visible"]),
            "nav_content_overlap_px": fixed_overlap_nav,
            "nav_system_overlap_px": fixed_nav_system_overlap,
            "clearance_px": fixed_clearance,
            "max_scroll": fixed_list["max_scroll"],
        },
        "naive": {
            "viewport_height": naive_viewport_h,
            "nav_rect": naive_nav,
            "system_nav_rect": system_nav,
            "list_max_scroll": naive_list["max_scroll"],
            "last_item_rect_screen": last_screen_naive,
            "last_item_viewport": nlast,
            "last_item_overlap_nav_px": naive_overlap_nav,
            "nav_overlap_system_px": naive_nav_system_overlap,
            "last_item_fully_covered_by_nav": naive_last_fully_covered,
            "last_item_visible_at_scroll_end": nlast["fully_visible"],
        },
        "proof": {
            "fixed_last_item_reachable": bool(last["fully_visible"]),
            "fixed_no_nav_content_overlap": fixed_overlap_nav <= _EPS,
            "fixed_nav_above_system_bar": fixed_nav_system_overlap <= _EPS,
            "naive_last_item_hidden": naive_last_fully_covered,
            "naive_nav_overlaps_content": naive_overlap_nav > 0,
            "canonical_fixture_strong": canonical_strong,
        },
    }


def mwv_usable_height(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """场景：进入半屏分屏后按真实可用高度排版，末项可滚动到导航栏之上。"""
    cfg = _config_from_seed(seed, kwargs)
    if args and isinstance(args[0], Mapping):
        cfg.update(dict(args[0]))
    return _usable_height_scenario(cfg)


# --------------------------------------------------------------------------- #
#  修复 2：表单按状态保留（配置变更重建不丢输入）
# --------------------------------------------------------------------------- #

DEFAULT_FORM_FIELDS: list[dict[str, str]] = [
    {"name": "name", "label": "姓名", "value": "王小明"},
    {"name": "phone", "label": "手机号", "value": "13800138"},
    {"name": "email", "label": "邮箱", "value": "wang@example"},
    {"name": "note", "label": "备注", "value": "分屏切换中填写的草稿，请勿清空"},
]

FORM_DEFAULTS: dict[str, Any] = {
    "form_id": "feedback-form",
    "fields": [dict(f) for f in DEFAULT_FORM_FIELDS],
    "focus": "note",
    "transitions": 8,
    "screen_width": SCREEN_WIDTH,
    "screen_height": SCREEN_HEIGHT,
    "nav_inset_bottom": NAV_BAR_INSET_BOTTOM,
    "status_inset_top": STATUS_BAR_INSET_TOP,
}


class FormKeeper:
    """应用/窗口级表单状态持有者。

    等价于 Android 的 ``ViewModel`` + ``SavedStateHandle``：配置变更导致
    Activity/页面重建时，Keeper 本身不被销毁，新页面从它重新水合；
    ``save_bundle`` / ``restore_bundle`` 模拟 ``onSaveInstanceState``
    的序列化往返，覆盖更极端的重建路径。
    """

    def __init__(self) -> None:
        self.forms: dict[str, dict[str, Any]] = {}
        self.revisions: dict[str, int] = {}

    def start(self, form_id: str, fields: Sequence[Mapping[str, str]],
              focus: str | None = None, cursor: int | None = None) -> dict[str, Any]:
        state = {
            "fields": {str(f["name"]): str(f.get("value", "")) for f in fields},
            "labels": {str(f["name"]): str(f.get("label", f["name"])) for f in fields},
            "focus": focus,
            "cursor": cursor if cursor is not None else 0,
            "dirty": False,
        }
        if focus is not None and cursor is None:
            state["cursor"] = len(state["fields"].get(focus, ""))
        self.forms[form_id] = state
        self.revisions[form_id] = 0
        return copy.deepcopy(state)

    def edit(self, form_id: str, field: str, value: str, cursor: int | None = None) -> None:
        state = self.forms.setdefault(form_id, {"fields": {}, "labels": {}, "focus": None,
                                               "cursor": 0, "dirty": False})
        state["fields"][field] = str(value)
        state["dirty"] = True
        if cursor is not None:
            state["cursor"] = int(cursor)
        elif state.get("focus") == field:
            state["cursor"] = len(str(value))
        self.revisions[form_id] = self.revisions.get(form_id, 0) + 1

    def focus(self, form_id: str, field: str, cursor: int | None = None) -> None:
        state = self.forms[form_id]
        state["focus"] = field
        state["cursor"] = len(state["fields"].get(field, "")) if cursor is None else int(cursor)

    def snapshot(self, form_id: str) -> dict[str, Any]:
        return copy.deepcopy(self.forms[form_id])

    def save_bundle(self, form_id: str) -> dict[str, Any]:
        state = self.forms[form_id]
        return {
            "bundle_version": 1,
            "form_id": form_id,
            "fields": copy.deepcopy(state["fields"]),
            "focus": state["focus"],
            "cursor": state["cursor"],
            "dirty": state["dirty"],
            "revision": self.revisions.get(form_id, 0),
        }

    def restore_bundle(self, bundle: Any) -> dict[str, Any]:
        """从 bundle 恢复；损坏/畸形输入安全降级为空表单而不是抛异常。"""
        if not isinstance(bundle, Mapping):
            bundle = {}
        form_id = str(bundle.get("form_id", "restored-form"))
        fields_raw = bundle.get("fields", {})
        fields = {str(k): str(v) for k, v in fields_raw.items()} if isinstance(fields_raw, Mapping) else {}
        state = {
            "fields": fields,
            "labels": {},
            "focus": bundle.get("focus") if isinstance(bundle.get("focus"), str) else None,
            "cursor": max(0, int(_num(bundle.get("cursor"), 0))),
            "dirty": bool(bundle.get("dirty", False)),
        }
        self.forms[form_id] = state
        self.revisions[form_id] = int(_num(bundle.get("revision"), 0))
        return copy.deepcopy(state)


class NaiveFormPage:
    """修复前的页面：表单字段只是 Activity 实例属性，重建即清空。"""

    def __init__(self, field_names: Sequence[str]) -> None:
        self.page_id = f"naive-page-{id(self) & 0xffff}"
        self.fields: dict[str, str] = {name: "" for name in field_names}
        self.focus: str | None = None


def _form_config_sequence(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    w = cfg["screen_width"]
    h = cfg["screen_height"]
    half = split_panes(w, h, 0.5, DIVIDER_HEIGHT)
    tight = split_panes(w, h, 0.4, DIVIDER_HEIGHT)
    full = make_rect(0, 0, w, h)
    return [
        {"step": 0, "from": "initial", "mode": "fullscreen", "window": full,
         "insets": make_insets(top=cfg["status_inset_top"], bottom=cfg["nav_inset_bottom"])},
        {"step": 1, "from": "fullscreen", "mode": "split-bottom", "window": half["bottom"],
         "insets": make_insets(top=0.0, bottom=cfg["nav_inset_bottom"])},
        {"step": 2, "from": "split-bottom", "mode": "fullscreen", "window": full,
         "insets": make_insets(top=cfg["status_inset_top"], bottom=cfg["nav_inset_bottom"])},
        {"step": 3, "from": "fullscreen", "mode": "split-bottom", "window": half["bottom"],
         "insets": make_insets(top=0.0, bottom=cfg["nav_inset_bottom"])},
        {"step": 4, "from": "split-bottom", "mode": "split-bottom-ratio-0.4", "window": tight["bottom"],
         "insets": make_insets(top=0.0, bottom=cfg["nav_inset_bottom"])},
        {"step": 5, "from": "split-bottom-ratio-0.4", "mode": "fullscreen", "window": full,
         "insets": make_insets(top=cfg["status_inset_top"], bottom=cfg["nav_inset_bottom"])},
        {"step": 6, "from": "fullscreen", "mode": "split-bottom", "window": half["bottom"],
         "insets": make_insets(top=0.0, bottom=cfg["nav_inset_bottom"])},
        {"step": 7, "from": "split-bottom", "mode": "fullscreen", "window": full,
         "insets": make_insets(top=cfg["status_inset_top"], bottom=cfg["nav_inset_bottom"])},
    ][: max(1, int(cfg["transitions"]))]


def _form_retain_scenario(cfg: Mapping[str, Any]) -> dict[str, Any]:
    c = _alias_config(FORM_DEFAULTS, cfg, {
        "form_id": ("id", "form", "form_key"),
        "focus": ("focused", "focus_field", "focused_field"),
        "transitions": ("recreate_count", "transition_count", "config_changes", "count"),
    })
    c["fields"] = _normalize_form_fields(c.get("fields"))
    form_id = str(c["form_id"])
    schema = c["fields"]
    field_names = [str(f["name"]) for f in schema]
    initial_values = {str(f["name"]): str(f.get("value", "")) for f in schema}
    focus = c.get("focus") or (field_names[-1] if field_names else None)

    keeper = FormKeeper()
    keeper.start(form_id, schema, focus=focus)
    # 用户填到一半：逐字段写入（模拟真实输入过程），最后停在 note
    for name in field_names:
        keeper.edit(form_id, name, initial_values[name])
    if focus is not None:
        keeper.focus(form_id, focus)
    before = keeper.snapshot(form_id)
    expected_cursor = before["cursor"]

    sequence = _form_config_sequence(c)
    transitions: list[dict[str, Any]] = []
    page_seq = 0
    for spec in sequence:
        # 配置变更：系统重建 Activity/页面（新对象、空白绑定）
        page_seq += 1
        new_page = {"page_id": f"page-{page_seq}", "fields": {n: "" for n in field_names},
                    "recreated": True}
        # 修复路径：新页面从存活的 Keeper 重新水合
        state = keeper.snapshot(form_id)
        new_page["fields"] = copy.deepcopy(state["fields"])
        new_page["focus"] = state["focus"]
        fields_equal = new_page["fields"] == before["fields"]
        focus_equal = new_page["focus"] == before["focus"]
        cursor_equal = keeper.forms[form_id]["cursor"] == expected_cursor
        transitions.append({
            "index": spec["step"],
            "from_mode": spec["from"],
            "to_mode": spec["mode"],
            "window_height": spec["window"]["height"],
            "window_rect": spec["window"],
            "recreated": True,
            "restored_from_keeper": True,
            "fields_equal": fields_equal,
            "focus_equal": focus_equal,
            "cursor_equal": cursor_equal,
            "page_id": new_page["page_id"],
        })

    all_preserved = all(t["fields_equal"] and t["focus_equal"] and t["cursor_equal"]
                        for t in transitions)

    # bundle 序列化往返（onSaveInstanceState / 进程重建等价路径）
    bundle = keeper.save_bundle(form_id)
    keeper2 = FormKeeper()
    restored = keeper2.restore_bundle(bundle)
    bundle_ok = (
        restored["fields"] == before["fields"]
        and restored["focus"] == before["focus"]
        and restored["cursor"] == expected_cursor
    )

    # 修复前朴素路径：状态挂在页面实例上，第一次重建即全部清空
    naive_page = NaiveFormPage(field_names)
    for name in field_names:
        naive_page.fields[name] = initial_values[name]
    naive_after_first = NaiveFormPage(field_names)  # 配置变更 -> 重建
    naive_lost = all(v == "" for v in naive_after_first.fields.values())
    naive_preserved = 0
    for _ in sequence[1:]:
        p = NaiveFormPage(field_names)
        if p.fields == initial_values:
            naive_preserved += 1

    # ``ok`` 表示修复机制成立：每次重建后字段/焦点/光标都保留且 bundle 往返一致。
    # 朴素路径“首次重建即清空”是对照证据，记录在 ``naive`` / ``proof``。
    ok = bool(all_preserved and bundle_ok and len(transitions) >= 1)
    canonical_strong = bool(ok and naive_lost and len(transitions) == 8
                             and len(field_names) == 4)
    return {
        "ok": ok,
        "fix": "form_retain",
        "mechanism": (
            "form state lives in a configuration-change-surviving FormKeeper "
            "(ViewModel/SavedStateHandle equivalent) keyed by form id; every "
            "recreated page rehydrates its fields, focus and cursor from it; a "
            "serialized bundle round-trip proves the saved-instance path too"
        ),
        "form_id": form_id,
        "field_names": field_names,
        "fields_before": copy.deepcopy(before["fields"]),
        "fields_after": keeper.snapshot(form_id)["fields"],
        "focus": before["focus"],
        "cursor": before["cursor"],
        "dirty": before["dirty"],
        "recreate_count": len(transitions),
        "preserved_transitions": sum(1 for t in transitions if t["fields_equal"]),
        "all_values_preserved": all_preserved,
        "transitions": transitions,
        "bundle_roundtrip": {
            "ok": bundle_ok,
            "bundle": bundle,
            "restored_fields": restored["fields"],
            "fields_equal": restored["fields"] == before["fields"],
            "focus_equal": restored["focus"] == before["focus"],
            "cursor_equal": restored["cursor"] == expected_cursor,
        },
        "naive": {
            "mechanism": "fields are instance attributes of the recreated page",
            "recreate_count": len(sequence),
            "fields_after_first_recreate": naive_after_first.fields,
            "preserved_transitions": naive_preserved,
            "lost_input": naive_lost,
        },
        "proof": {
            "every_recreate_preserves_input": all_preserved,
            "bundle_survives_roundtrip": bundle_ok,
            "naive_recreate_clears_form": naive_lost,
            "canonical_fixture_strong": canonical_strong,
        },
    }


def mwv_form_retain(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """场景：分屏↔全屏多次配置变更重建页面，填到一半的表单原样保留。"""
    cfg = _config_from_seed(seed, kwargs)
    if args and isinstance(args[0], Mapping):
        cfg.update(dict(args[0]))
    return _form_retain_scenario(cfg)


# --------------------------------------------------------------------------- #
#  修复 3：键盘按可见区域避让
# --------------------------------------------------------------------------- #

IME_DEFAULTS: dict[str, Any] = {
    "screen_width": SCREEN_WIDTH,
    "screen_height": SCREEN_HEIGHT,
    "ratio": SPLIT_RATIO,
    "divider_height": DIVIDER_HEIGHT,
    "ime_height": 820.0,
    "caret_top": 760.0,
    "caret_bottom": 808.0,
    "field_top": 700.0,
    "field_bottom": 820.0,
    "content_height": 1200.0,
    "margin": 24.0,
}


def visible_strip(window: Mapping[str, Any], ime_rect: Mapping[str, Any]) -> dict[str, Any]:
    """窗口中未被 IME 遮挡的条带（IME 自屏幕底部升起）。

    关键：可见区域是 ``window`` 与 IME 遮挡区求交后的补集，
    因此分屏上窗与 IME 不相交时 inset 必须为 0，而不是套用整屏键盘高度。
    """
    win = rect_of(window)
    ime = rect_of(ime_rect)
    coverage = overlap_rect(win, ime)
    covered_height = coverage["height"] if coverage else 0.0
    vis_top = win["top"]
    vis_bottom = min(win["bottom"], ime["top"])
    if vis_bottom < vis_top:
        vis_bottom = vis_top
    visible = make_rect(win["left"], vis_top, win["right"], vis_bottom)
    return {
        "window": win,
        "ime_rect": ime,
        "ime_intersection": coverage,
        "covered_height": covered_height,
        "ime_inset_in_window": min(win["height"], covered_height),
        "visible_rect": visible,
        "visible_height": visible["height"],
        "crosses_window_top": ime["top"] <= win["top"] + _EPS,
    }


def resolve_caret_scroll(*, caret_top: Any, caret_bottom: Any, viewport_height: Any,
                         content_height: Any, scroll: Any = 0.0, margin: Any = 0.0) -> dict[str, Any]:
    """计算让 caret（含安全边距）进入视口所需的滚动量，并钳制到滚动范围。"""
    ct = _num(caret_top, 0.0)
    cb = _num(caret_bottom, ct)
    vh = max(0.0, _num(viewport_height, 0.0))
    ch = max(0.0, _num(content_height, vh))
    m = max(0.0, _num(margin, 0.0))
    current = max(0.0, _num(scroll, 0.0))
    max_scroll = max(0.0, ch - vh)

    lo = max(0.0, cb + m - vh)          # 让底边（含 margin）可见所需的最小滚动
    hi = min(max_scroll, max(0.0, ct - m))  # 让顶边（含 margin）不越界的最大滚动
    margin_ok = lo <= hi + _EPS
    if margin_ok:
        target = min(max(current, lo), hi)
    else:
        # 视口连 caret+margin 都放不下：退化为保证 caret 本身可见
        lo2 = max(0.0, cb - vh)
        hi2 = min(max_scroll, max(0.0, ct))
        target = min(max(current, lo2), hi2) if lo2 <= hi2 + _EPS else min(current, max_scroll)
        m = 0.0
    target = min(max(0.0, target), max_scroll)

    post_top = ct - target
    post_bottom = cb - target
    return {
        "scroll_before": current,
        "scroll_target": target,
        "delta": target - current,
        "max_scroll": max_scroll,
        "caret_top_after_viewport": post_top,
        "caret_bottom_after_viewport": post_bottom,
        "caret_visible": post_top >= -_EPS and post_bottom <= vh + _EPS,
        "margin_ok": (post_top >= m - _EPS and post_bottom <= vh - m + _EPS) if margin else False,
        "viewport_height": vh,
        "margin": m,
        "degenerate": vh < (cb - ct) + 2 * _num(margin, 0.0) - _EPS,
    }


def _ime_inset_scenario(cfg: Mapping[str, Any]) -> dict[str, Any]:
    c = _alias_config(IME_DEFAULTS, cfg, {
        "screen_width": ("width", "W", "viewport_width"),
        "screen_height": ("screen_h", "device_height", "viewport_height"),
        "ratio": ("split_ratio", "split", "ratio"),
        "divider_height": ("divider", "divider_thickness"),
        "ime_height": ("height", "keyboard_height", "keyboard", "ime", "kb_height", "keyboard_h"),
        "margin": ("caret_margin", "avoid_margin", "bottom_margin"),
        "content_height": ("scroll_content_height", "content_h"),
        "caret_top": ("caret_y", "caret_top_px"),
        "caret_bottom": ("caret_bottom_px", "caret_y2"),
    })
    w, h = c["screen_width"], c["screen_height"]
    panes = split_panes(w, h, c["ratio"], c["divider_height"])
    bottom_win = panes["bottom"]
    top_win = panes["top"]
    ime_h = max(0.0, c["ime_height"])
    ime_rect = make_rect(0, h - ime_h, w, h)

    strip = visible_strip(bottom_win, ime_rect)
    avoidance = resolve_caret_scroll(
        caret_top=c["caret_top"], caret_bottom=c["caret_bottom"],
        viewport_height=strip["visible_height"],
        content_height=c["content_height"], scroll=0.0, margin=c["margin"],
    )
    # caret / 输入框在屏幕坐标中的位置（内容原点 = 下窗顶边，初始 scroll=0）
    caret_before_screen = make_rect(0, bottom_win["top"] + c["caret_top"],
                                    w, bottom_win["top"] + c["caret_bottom"])
    field_before_screen = make_rect(0, bottom_win["top"] + c["field_top"],
                                    w, bottom_win["top"] + c["field_bottom"])
    caret_after_screen = make_rect(
        0, bottom_win["top"] + avoidance["caret_top_after_viewport"],
        w, bottom_win["top"] + avoidance["caret_bottom_after_viewport"],
    )
    caret_covered_before = overlap_height(caret_before_screen, ime_rect)
    caret_clearance_after = ime_rect["top"] - caret_after_screen["bottom"]

    # 对照 1：分屏上窗与同一 IME 不相交 -> 正确 inset 必须为 0
    top_strip = visible_strip(top_win, ime_rect)

    # 对照 2：修复前朴素实现把整屏 IME 高度当作平移量，直接把输入框上移，
    #         结果被下窗上边界（分割线）裁剪到不可见
    naive_translation = -ime_h
    naive_field_after = make_rect(
        field_before_screen["left"], field_before_screen["top"] + naive_translation,
        field_before_screen["right"], field_before_screen["bottom"] + naive_translation,
    )
    naive_caret_after = make_rect(
        caret_before_screen["left"], caret_before_screen["top"] + naive_translation,
        caret_before_screen["right"], caret_before_screen["bottom"] + naive_translation,
    )
    naive_field_visible_in_window = overlap_height(naive_field_after, bottom_win)
    naive_pushed_beyond_top = naive_field_after["bottom"] <= bottom_win["top"] + _EPS
    naive_input_invisible = naive_field_visible_in_window <= _EPS

    # 边界叠加压力场景：IME 高到其顶边切入分割线带（键盘区域与分屏边界叠加）
    stress_ime_h = h - panes["divider"]["top"] + 24.0  # ime_top 落在分割线带内
    stress_ime = make_rect(0, h - stress_ime_h, w, h)
    stress_strip = visible_strip(bottom_win, stress_ime)
    crosses_divider = overlap_rect(stress_ime, panes["divider"]) is not None
    stress_avoid = resolve_caret_scroll(
        caret_top=c["caret_top"], caret_bottom=c["caret_bottom"],
        viewport_height=stress_strip["visible_height"],
        content_height=c["content_height"], scroll=0.0, margin=c["margin"],
    )
    stress_handled = (
        stress_strip["visible_height"] >= -_EPS
        and stress_avoid["scroll_target"] >= 0
        and stress_avoid["scroll_target"] <= stress_avoid["max_scroll"] + _EPS
        and isinstance(stress_strip["ime_inset_in_window"], float)
    )
    stress_action = "request_window_resize_then_scroll" if stress_strip["visible_height"] < 24 else "scroll_into_visible_strip"

    # ``ok`` 表达“修复机制在当前输入上成立”：可见条带非退化时 caret 必须
    # 被避让进可见区且满足边距，inset 必须按窗口求交（上窗不被键盘污染）。
    # 严格的 canonical 夹具数值与朴素对照见 ``proof`` / ``naive`` / ``boundary_stress``。
    fixed_core_ok = bool(
        strip["visible_height"] >= 0
        and avoidance["caret_visible"]
        and (avoidance["margin_ok"] or avoidance["degenerate"])
        and top_strip["ime_inset_in_window"] <= _EPS
        and stress_handled
    )
    # canonical 默认夹具（seed=1）下的强证据：解析滚动量、朴素实现失败、
    # 分割线边界叠加压力全部成立。
    canonical_strong = bool(
        abs(avoidance["delta"] - 476.0) <= _EPS
        and abs(caret_clearance_after - c["margin"]) <= _EPS
        and caret_covered_before > 0
        and top_strip["visible_height"] == top_win["height"]
        and naive_input_invisible
        and naive_pushed_beyond_top
        and crosses_divider
    )
    ok = fixed_core_ok

    return {
        "ok": ok,
        "fix": "ime_inset",
        "mechanism": (
            "intersect the IME rectangle with the dispatched window bounds to get the "
            "real visible strip; derive the IME inset from that intersection and "
            "scroll the focused caret (with margin) into the strip, clamped to the "
            "scroll range; never translate by the raw full-screen IME height"
        ),
        "screen": {"width": w, "height": h},
        "window": bottom_win,
        "top_window": top_win,
        "divider": panes["divider"],
        "ime_rect": ime_rect,
        "visible": strip,
        "avoidance": avoidance,
        "caret_before_screen": caret_before_screen,
        "field_before_screen": field_before_screen,
        "caret_after_fixed_screen": caret_after_screen,
        "caret_covered_by_ime_before_px": caret_covered_before,
        "caret_clearance_to_ime_after_px": caret_clearance_after,
        "fixed": {
            "scroll_delta": avoidance["delta"],
            "scroll_target": avoidance["scroll_target"],
            "caret_visible": avoidance["caret_visible"],
            "margin_ok": avoidance["margin_ok"],
            "within_window": overlap_rect(caret_after_screen, bottom_win) is not None
            or (caret_after_screen["top"] >= bottom_win["top"] - _EPS
                and caret_after_screen["bottom"] <= bottom_win["bottom"] + _EPS),
            "visible_height": strip["visible_height"],
            "ime_inset_in_window": strip["ime_inset_in_window"],
        },
        "top_pane_clipping": {
            "ime_rect": ime_rect,
            "visible_height": top_strip["visible_height"],
            "ime_inset_in_window": top_strip["ime_inset_in_window"],
            "correct_zero_inset": top_strip["ime_inset_in_window"] <= _EPS,
        },
        "naive": {
            "method": "translation_y = -raw_ime_height (full-screen coordinate assumption)",
            "translation_y": naive_translation,
            "field_after_screen": naive_field_after,
            "caret_after_screen": naive_caret_after,
            "field_visible_px_in_window": naive_field_visible_in_window,
            "pushed_beyond_split_top": naive_pushed_beyond_top,
            "input_invisible": naive_input_invisible,
        },
        "boundary_stress": {
            "ime_height": stress_ime_h,
            "ime_rect": stress_ime,
            "crosses_divider": crosses_divider,
            "visible_height": stress_strip["visible_height"],
            "ime_inset_in_window": stress_strip["ime_inset_in_window"],
            "caret_scroll": stress_avoid,
            "fallback_action": stress_action,
            "handled_safely": stress_handled,
        },
        "proof": {
            "fixed_caret_visible_in_visible_strip": avoidance["caret_visible"] and avoidance["margin_ok"],
            "ime_inset_clipped_to_window": top_strip["ime_inset_in_window"] <= _EPS,
            "naive_raw_translation_hides_input": naive_input_invisible,
            "divider_overlap_stress_handled": crosses_divider and stress_handled,
            "canonical_fixture_strong": canonical_strong,
        },
    }


def mwv_ime_inset(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """场景：分屏下弹出键盘，按可见区域把聚焦输入框避让到键盘上方。"""
    cfg = _config_from_seed(seed, kwargs)
    if args and isinstance(args[0], Mapping):
        cfg.update(dict(args[0]))
    return _ime_inset_scenario(cfg)


# --------------------------------------------------------------------------- #
#  修复 4：单例按窗口隔离
# --------------------------------------------------------------------------- #


class Player:
    """单个窗口私有的播放器实例（窗口作用域单例）。"""

    def __init__(self, window_id: str) -> None:
        self.window_id = window_id
        self.state = "idle"          # idle | playing | paused
        self.position = 0.0          # 秒（逻辑时钟推进）
        self.play_count = 0
        self.pause_count = 0

    def play(self) -> dict[str, Any]:
        self.state = "playing"
        self.play_count += 1
        return self.snapshot()

    def pause(self) -> dict[str, Any]:
        if self.state == "playing":
            self.state = "paused"
            self.pause_count += 1
        return self.snapshot()

    def tick(self, dt: float) -> dict[str, Any]:
        if self.state == "playing":
            self.position += max(0.0, _num(dt, 0.0))
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {"window_id": self.window_id, "state": self.state,
                "position": round(self.position, 6),
                "play_count": self.play_count, "pause_count": self.pause_count}


class WindowScopedPlayerRegistry:
    """以窗口实例 id 为作用域键的播放器注册表。

    每个窗口在其生命周期内 ``acquire`` 得到同一个 Player（窗口内单例），
    不同窗口拿到的是互相独立的实例；窗口销毁后 ``release``，再次获取会
    创建新实例。注册表本身由多窗口宿主持有，不挂在某个 Activity 上，
    因此配置变更重建页面时同一窗口的播放器不丢、不换。
    """

    def __init__(self) -> None:
        self._players: dict[str, Player] = {}
        self.events: list[dict[str, Any]] = []

    def acquire(self, window_id: str) -> Player:
        if window_id not in self._players:
            self._players[window_id] = Player(window_id)
            self.events.append({"action": "create", "window": window_id})
        self.events.append({"action": "acquire", "window": window_id})
        return self._players[window_id]

    def release(self, window_id: str) -> bool:
        existed = self._players.pop(window_id, None) is not None
        if existed:
            self.events.append({"action": "release", "window": window_id})
        return existed

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {wid: p.snapshot() for wid, p in sorted(self._players.items())}


class GlobalPlayer:
    """修复前的全局单例：状态挂在类上，所有窗口/句柄共享同一份播放状态。"""

    _state = "idle"
    _position = 0.0

    def play(self) -> None:
        type(self)._state = "playing"

    def pause(self) -> None:
        type(self)._state = "paused"

    def tick(self, dt: float) -> None:
        if type(self)._state == "playing":
            type(self)._position += max(0.0, _num(dt, 0.0))

    @classmethod
    def reset(cls) -> None:
        cls._state = "idle"
        cls._position = 0.0


SINGLETON_DEFAULTS: dict[str, Any] = {
    "window_a": "split-window-101",
    "window_b": "split-window-102",
    "tick_dt": 10.0,
    "extra_tick_dt": 5.0,
}


def _singleton_scope_scenario(cfg: Mapping[str, Any]) -> dict[str, Any]:
    c = _alias_config(SINGLETON_DEFAULTS, cfg, {
        "window_a": ("window_a_id", "first_window", "window1"),
        "window_b": ("window_b_id", "second_window", "window2"),
        "tick_dt": ("tick", "dt", "step_seconds"),
        "extra_tick_dt": ("extra_tick", "dt2"),
    })
    windows_raw = c.get("windows")
    if isinstance(windows_raw, Sequence) and not isinstance(windows_raw, (str, bytes, bytearray)):
        ws = [str(w) for w in windows_raw if w is not None]
        if len(ws) >= 2:
            c["window_a"], c["window_b"] = ws[0], ws[1]
    wa, wb = str(c["window_a"]), str(c["window_b"])
    dt = _num(c["tick_dt"], 10.0)
    dt2 = _num(c["extra_tick_dt"], 5.0)

    registry = WindowScopedPlayerRegistry()
    pa = registry.acquire(wa)
    pb = registry.acquire(wb)
    pa_again = registry.acquire(wa)           # 同一窗口内仍是同一实例
    pb_again = registry.acquire(wb)
    distinct = pa is not pb
    within_window_singleton = pa is pa_again and pb is pb_again

    pa.play()
    pb.play()
    pa.tick(dt)
    pb.tick(dt)
    a_playing_before_pause = pa.state == "playing" and pb.state == "playing"
    pos_after_first_tick = {"A": pa.position, "B": pb.position}

    pa.pause()                               # 一边暂停
    pa.tick(dt)                              # 暂停的 A 不走时
    pb.tick(dt)                              # B 继续播放走时

    a_state_after_pause = pa.state
    b_state_after_a_pause = pb.state
    pos_a = pa.position
    pos_b = pb.position

    # 配置变更重建 A 的页面：注册表在窗口作用域存活，拿回同一个播放器
    recreated_page = {"page_id": "page-A-recreated", "bound_to": wa}
    pa_after_recreate = registry.acquire(wa)
    survives_recreate = pa_after_recreate is pa
    state_preserved_across_recreate = pa_after_recreate.state == "paused"
    position_preserved = pa_after_recreate.position == pos_a
    recreated_page["player"] = pa_after_recreate.snapshot()

    # 重建后继续推进逻辑时钟：A 已暂停不走时，B 仍在播放并继续走时
    pa_after_recreate.tick(dt2)
    pb.tick(dt2)
    pos_a_final = pa_after_recreate.position
    pos_b_final = pb.position

    # 窗口 B 全程未受影响
    b_still_playing = pb.state == "playing"

    # 窗口销毁 -> release -> 再次获取是全新实例（作用域生命周期正确）
    registry.release(wb)
    pb_new = registry.acquire(wb)
    release_recreates = pb_new is not pb and pb_new.state == "idle"

    # ---- 对照：全局单例的争用 ----
    GlobalPlayer.reset()
    ga = GlobalPlayer()
    gb = GlobalPlayer()
    ga.play()                                # A 窗口播放
    gb.play()                                # B 窗口也播放（共享状态）
    ga.tick(10)
    ga.pause()                               # A 暂停 -> 类级状态变 paused
    global_coupling = GlobalPlayer._state == "paused" and ga is not gb  # 两个句柄
    global_b_sees_pause = GlobalPlayer._state == "paused"
    ga.tick(10)                              # paused 时不走时（两边都停）

    ok = bool(
        distinct and within_window_singleton
        and a_playing_before_pause
        and a_state_after_pause == "paused"
        and b_state_after_a_pause == "playing"
        and b_still_playing
        and abs(pos_a_final - dt) <= _EPS
        and abs(pos_b_final - 2 * dt - dt2) <= _EPS
        and survives_recreate and state_preserved_across_recreate and position_preserved
        and release_recreates
        and global_coupling and global_b_sees_pause
    )

    return {
        "ok": ok,
        "fix": "singleton_scope",
        "mechanism": (
            "the player is a window-scoped singleton looked up from a registry "
            "keyed by stable window instance id; each split window owns an "
            "independent Player with its own transport state; the registry "
            "survives Activity recreation and is torn down when the window dies"
        ),
        "windows": [wa, wb],
        "registry_snapshot": registry.snapshot(),
        "instance_identity": {
            "a_distinct_from_b": distinct,
            "a_reacquire_same": pa is pa_again,
            "b_reacquire_same": pb is pb_again,
            "within_window_singleton": within_window_singleton,
        },
        "script": [
            {"action": "acquire", "window": wa},
            {"action": "acquire", "window": wb},
            {"action": "play", "window": wa},
            {"action": "play", "window": wb},
            {"action": "tick", "dt": dt, "note": "both advance"},
            {"action": "pause", "window": wa},
            {"action": "tick", "dt": dt, "note": "A frozen, B advances"},
            {"action": "config_change_recreate", "window": wa},
            {"action": "acquire", "window": wa, "note": "same window-scoped player"},
            {"action": "tick", "dt": dt2, "window": wa, "note": "A paused: frozen"},
            {"action": "tick", "dt": dt2, "window": wb, "note": "B playing: advances"},
            {"action": "release", "window": wb},
            {"action": "acquire", "window": wb, "note": "new player after window death"},
        ],
        "after_contention": {
            "A": pa_after_recreate.snapshot(),
            "B": pb.snapshot(),
            "positions_after_first_tick": pos_after_first_tick,
        },
        "cross_window_isolation": {
            "a_state": a_state_after_pause,
            "b_state": b_state_after_a_pause,
            "a_position_final": pos_a_final,
            "b_position_final": pos_b_final,
            "a_paused_b_playing": a_state_after_pause == "paused"
            and b_state_after_a_pause == "playing",
        },
        "recreate": {
            "page": recreated_page,
            "same_player_instance": survives_recreate,
            "state_preserved": state_preserved_across_recreate,
            "position_preserved": position_preserved,
        },
        "lifecycle": {"release_b_then_acquire_creates_new": release_recreates},
        "naive_global_singleton": {
            "mechanism": "one class-level player state shared by every window",
            "two_handles_distinct_objects": ga is not gb,
            "state_after_a_pause": GlobalPlayer._state,
            "b_window_stopped_too": global_b_sees_pause,
            "coupling_demonstrated": global_coupling,
        },
        "proof": {
            "players_isolated_per_window": distinct
            and a_state_after_pause == "paused"
            and b_state_after_a_pause == "playing",
            "window_scoped_singleton_within_window": within_window_singleton,
            "player_survives_config_recreate": survives_recreate,
            "global_singleton_couples_windows": global_coupling,
        },
    }


def mwv_singleton_scope(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """场景：两个分屏窗口同时存在，播放器按窗口隔离，暂停互不影响。"""
    cfg = _config_from_seed(seed, kwargs)
    if args and isinstance(args[0], Mapping):
        cfg.update(dict(args[0]))
    return _singleton_scope_scenario(cfg)


# --------------------------------------------------------------------------- #
#  修复 5：重算按帧合并
# --------------------------------------------------------------------------- #


class FrameCoalescer:
    """帧内合并器：同一帧内到达的多次 resize 只保留最新 bounds，
    帧边界 ``flush`` 时至多触发一次重算（等价于 Choreographer 一帧一次
    ``requestLayout`` 回调合并）。"""

    def __init__(self, recompute: Any = None) -> None:
        self._pending: dict[str, Any] | None = None
        self._has_pending = False
        self.raw_events = 0
        self.recompute_count = 0
        self.applied: list[dict[str, Any]] = []
        self._recompute = recompute

    def on_resize(self, bounds: Any) -> None:
        self.raw_events += 1
        self._pending = copy.deepcopy(bounds)
        self._has_pending = True

    def flush(self, frame_id: Any = None) -> dict[str, Any] | None:
        if not self._has_pending:
            return None
        bounds = self._pending
        self._pending = None
        self._has_pending = False
        self.recompute_count += 1
        cost = self._recompute(bounds) if callable(self._recompute) else None
        record = {"frame": frame_id, "bounds": copy.deepcopy(bounds), "cost_ms": cost}
        self.applied.append(record)
        return record


FRAME_MERGE_DEFAULTS: dict[str, Any] = {
    "frames": 60,
    "events_per_frame": 5,
    "ratio_from": 0.50,
    "ratio_to": 0.30,
    "screen_width": SCREEN_WIDTH,
    "screen_height": SCREEN_HEIGHT,
    "divider_height": DIVIDER_HEIGHT,
    "list_items": 48,
    "base_cost_ms": LAYOUT_BASE_COST_MS,
    "item_cost_ms": LAYOUT_COST_PER_ITEM_MS,
    "frame_budget_ms": FRAME_BUDGET_MS,
}


def _drag_event_stream(c: Mapping[str, Any]) -> list[dict[str, Any]]:
    """生成拖拽分割线的确定性 resize 事件流：每帧 events_per_frame 个事件。"""
    frames = max(1, int(c["frames"]))
    epf = max(1, int(c["events_per_frame"]))
    total = frames * epf
    w, h = c["screen_width"], c["screen_height"]
    dh = c["divider_height"]
    events: list[dict[str, Any]] = []
    for i in range(total):
        progress = i / max(1, total - 1)
        ratio = c["ratio_from"] + (c["ratio_to"] - c["ratio_from"]) * progress
        center = round(h * ratio)
        dtop = center - dh / 2.0
        dbot = center + dh / 2.0
        bounds = make_rect(0, round(dbot), round(w), round(h))
        events.append({
            "i": i,
            "frame": i // epf,
            "ratio": round(ratio, 6),
            "divider_center_y": center,
            "bounds": bounds,
        })
    return events


def _layout_cost(c: Mapping[str, Any], bounds: Mapping[str, Any]) -> float:
    """一次布局重算的模拟耗时：固定开销 + 列表行数 × 单行布局成本。"""
    return float(c["base_cost_ms"]) + int(c["list_items"]) * float(c["item_cost_ms"])


def _normalize_resize_events(raw: Sequence[Any], c: Mapping[str, Any]) -> list[dict[str, Any]]:
    """把调用方提供的 resize 事件（矩形/Mapping/标量）归一化为流事件。"""
    epf = max(1, int(c["events_per_frame"]))
    events: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        frame = i // epf
        bounds: dict[str, float]
        if isinstance(item, Mapping):
            if isinstance(item.get("bounds"), Mapping):
                bounds = rect_of(item["bounds"])
            elif any(k in item for k in ("left", "top", "right", "bottom", "width", "height", "w", "h")):
                bounds = rect_of(item)
            else:
                bounds = make_rect(0, 0, c["screen_width"], _num(item.get("height", item.get("h")), c["screen_height"]))
            frame = int(_num(item.get("frame", i // epf), i // epf))
        else:
            bounds = rect_of(item)
        events.append({"i": i, "frame": frame, "ratio": 0.0,
                       "divider_center_y": bounds["top"], "bounds": bounds})
    return events


def _frame_merge_scenario(cfg: Mapping[str, Any]) -> dict[str, Any]:
    c = _alias_config(FRAME_MERGE_DEFAULTS, cfg, {
        "frames": ("frame_count", "num_frames"),
        "events_per_frame": ("batch_size", "events_per_batch", "per_frame"),
        "list_items": ("item_count", "items", "rows"),
        "ratio_from": ("from_ratio", "start_ratio"),
        "ratio_to": ("to_ratio", "end_ratio"),
        "screen_width": ("width", "W"),
        "screen_height": ("height", "H"),
    })
    raw_events_cfg = c.get("events")
    if isinstance(raw_events_cfg, Sequence) and not isinstance(raw_events_cfg, (str, bytes, bytearray)) and len(raw_events_cfg):
        events = _normalize_resize_events(raw_events_cfg, c)
    else:
        events = _drag_event_stream(c)
    budget = float(c["frame_budget_ms"])
    cost_one = _layout_cost(c, events[0]["bounds"])

    # ---- 朴素：每个 resize 事件立即重算，按帧汇总工作量判定掉帧 ----
    naive_recomputes = len(events)
    naive_frame_work: dict[int, float] = {}
    for ev in events:
        naive_frame_work[ev["frame"]] = naive_frame_work.get(ev["frame"], 0.0) + cost_one
    naive_dropped = sum(1 for work in naive_frame_work.values() if work > budget + _EPS)
    naive_max_frame_work = max(naive_frame_work.values())
    naive_total_ms = naive_recomputes * cost_one

    # ---- 修复：帧内合并，帧边界用最新 bounds 重算一次 ----
    coalescer = FrameCoalescer(recompute=lambda b: _layout_cost(c, b))
    frame_applied: list[dict[str, Any]] = []
    for ev in events:
        coalescer.on_resize(ev["bounds"])
        if ev["i"] == len(events) - 1 or ev["frame"] != events[ev["i"] + 1]["frame"]:
            record = coalescer.flush(frame_id=ev["frame"])
            if record is not None:
                frame_applied.append(record)
    coalesced_recomputes = coalescer.recompute_count
    coalesced_frame_work = [r["cost_ms"] for r in frame_applied]
    coalesced_dropped = sum(1 for cost in coalesced_frame_work if cost > budget + _EPS)
    coalesced_max_frame_work = max(coalesced_frame_work) if coalesced_frame_work else 0.0
    coalesced_total_ms = sum(coalesced_frame_work)

    # 合并后最终布局必须等于最后一个原始事件的 bounds（latest-wins 不丢结果）
    final_applied = frame_applied[-1]["bounds"]
    last_event_bounds = events[-1]["bounds"]
    final_matches = final_applied == last_event_bounds
    per_frame_latest_match = all(
        frame_applied[f]["bounds"] == next(
            ev["bounds"] for ev in reversed(events) if ev["frame"] == f
        )
        for f in range(len(frame_applied))
    )

    # ---- 状态化合并器小实验：帧内多次 post，flush 只重算且取最新 ----
    merger = FrameCoalescer(recompute=lambda b: _layout_cost(c, b))
    b1 = make_rect(0, 1224, 1080, 2400)
    b2 = make_rect(0, 1300, 1080, 2400)
    b3 = make_rect(0, 1376, 1080, 2400)
    merger.on_resize(b1)
    merger.on_resize(b2)
    merger.on_resize(b3)
    recomputes_before_flush = merger.recompute_count
    flushed = merger.flush(frame_id=99)
    merger.flush(frame_id=100)  # 空帧
    merger_demo = {
        "posts_without_flush": 3,
        "recomputes_before_flush": recomputes_before_flush,
        "recomputes_after_one_flush": merger.recompute_count,
        "applied_bounds_are_latest": flushed is not None and flushed["bounds"] == b3,
        "empty_flush_adds_recompute": merger.recompute_count == 1,
    }

    # ``ok`` 表达合并机制在当前事件流上成立：重算次数不增、最终布局取最新
    # bounds、状态化合并器帧内只算一次。canonical 60 帧 x5 事件的严格掉帧
    # 对照放在 ``proof.canonical_fixture_strong``。
    core_ok = bool(
        (len(events) <= 1 or coalesced_recomputes < naive_recomputes)
        and final_matches and per_frame_latest_match
        and coalesced_dropped <= naive_dropped
        and merger_demo["recomputes_before_flush"] == 0
        and merger_demo["recomputes_after_one_flush"] == 1
        and merger_demo["applied_bounds_are_latest"]
        and merger_demo["empty_flush_adds_recompute"]
    )
    canonical_strong = bool(
        len(events) == 300
        and coalesced_recomputes == 60
        and naive_recomputes == 300
        and naive_dropped == 60
        and coalesced_dropped == 0
        and coalesced_max_frame_work <= budget + _EPS
        and naive_max_frame_work > budget + _EPS
    )
    ok = core_ok

    return {
        "ok": ok,
        "fix": "frame_merge",
        "mechanism": (
            "resize callbacks are coalesced per vsync frame: only the newest bounds "
            "is retained while events arrive; at the frame boundary a single layout "
            "pass runs with that latest bounds, so recompute count drops from one "
            "per event to at most one per frame and frame work stays under budget"
        ),
        "stream": {
            "frames": int(c["frames"]),
            "events_per_frame": int(c["events_per_frame"]),
            "raw_resize_events": len(events),
            "ratio_from": c["ratio_from"],
            "ratio_to": c["ratio_to"],
            "first_bounds": events[0]["bounds"],
            "last_bounds": last_event_bounds,
        },
        "cost_model": {"layout_cost_per_recompute_ms": round(cost_one, 4),
                       "frame_budget_ms": budget, "list_items": c["list_items"]},
        "naive": {
            "recompute_count": naive_recomputes,
            "total_layout_ms": round(naive_total_ms, 3),
            "max_work_per_frame_ms": round(naive_max_frame_work, 3),
            "dropped_frames": naive_dropped,
            "jank": naive_dropped > 0,
        },
        "coalesced": {
            "recompute_count": coalesced_recomputes,
            "events_collapsed": len(events) - coalesced_recomputes,
            "total_layout_ms": round(coalesced_total_ms, 3),
            "max_work_per_frame_ms": round(coalesced_max_frame_work, 3),
            "dropped_frames": coalesced_dropped,
            "jank": coalesced_dropped > 0,
            "recompute_ratio": round(coalesced_recomputes / len(events), 4),
            "applied_bounds_sequence": [r["bounds"] for r in frame_applied],
        },
        "correctness": {
            "final_bounds_matches_last_event": final_matches,
            "every_frame_applies_latest_bounds": per_frame_latest_match,
        },
        "merger_demo": merger_demo,
        "proof": {
            "recomputes_merged_per_frame": coalesced_recomputes < naive_recomputes,
            "coalesced_no_dropped_frames": coalesced_dropped == 0,
            "naive_drops_frames": naive_dropped > 0,
            "merge_preserves_final_layout": final_matches,
            "canonical_fixture_strong": canonical_strong,
        },
    }


def mwv_frame_merge(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """场景：拖拽分割线产生 300 次连续 resize，帧内合并后每帧只重算一次。"""
    cfg = _config_from_seed(seed, kwargs)
    if args and isinstance(args[0], Mapping):
        cfg.update(dict(args[0]))
    return _frame_merge_scenario(cfg)


# --------------------------------------------------------------------------- #
#  修复 6：导航按安全区排版
# --------------------------------------------------------------------------- #

SAFE_AREA_DEFAULTS: dict[str, Any] = {
    "screen_width": SCREEN_WIDTH,
    "screen_height": SCREEN_HEIGHT,
    "ratio": SPLIT_RATIO,
    "divider_height": DIVIDER_HEIGHT,
    "status_inset_top": STATUS_BAR_INSET_TOP,
    "nav_inset_bottom": NAV_BAR_INSET_BOTTOM,
    "gesture_nav_inset_bottom": GESTURE_NAV_INSET_BOTTOM,
    "app_top_bar_height": APP_TOP_BAR_HEIGHT,
    "app_bottom_nav_height": APP_BOTTOM_NAV_HEIGHT,
}


def _safe_area_mode_result(mode: str, nav_bottom: float, c: Mapping[str, Any]) -> dict[str, Any]:
    w, h = c["screen_width"], c["screen_height"]
    panes = split_panes(w, h, c["ratio"], c["divider_height"])
    status = c["status_inset_top"]
    top_h = c["app_top_bar_height"]
    nav_h = c["app_bottom_nav_height"]

    if mode == "fullscreen":
        target_window = panes["screen"]
        insets = make_insets(top=status, bottom=nav_bottom)
        system_top = make_rect(0, 0, w, status)
        system_bottom = make_rect(0, h - nav_bottom, w, h)
    elif mode == "split-top":
        target_window = panes["top"]
        insets = make_insets(top=status, bottom=0.0)
        system_top = make_rect(0, 0, w, status)
        system_bottom = None
    else:  # split-bottom
        target_window = panes["bottom"]
        insets = make_insets(top=0.0, bottom=nav_bottom)
        system_top = None
        system_bottom = make_rect(0, h - nav_bottom, w, h)

    laid = layout_available(target_window, insets, top_bar_h=top_h, bottom_nav_h=nav_h)
    top_bar = laid["top_bar"]
    bottom_nav = laid["bottom_nav"]

    checks = {
        "top_bar_below_status": True,
        "bottom_nav_above_system_nav": True,
        "top_bar_inside_window": True,
        "bottom_nav_inside_window": True,
        "no_bar_overlap": True,
    }
    overlaps: dict[str, float] = {}
    if top_bar is not None and system_top is not None:
        overlaps["top_bar_status"] = overlap_height(top_bar, system_top)
        checks["top_bar_below_status"] = overlaps["top_bar_status"] <= _EPS
    if bottom_nav is not None and system_bottom is not None:
        overlaps["bottom_nav_system_nav"] = overlap_height(bottom_nav, system_bottom)
        checks["bottom_nav_above_system_nav"] = overlaps["bottom_nav_system_nav"] <= _EPS
    if top_bar is not None:
        checks["top_bar_inside_window"] = (
            top_bar["top"] >= target_window["top"] - _EPS
            and top_bar["bottom"] <= target_window["bottom"] + _EPS
        )
    if bottom_nav is not None:
        checks["bottom_nav_inside_window"] = (
            bottom_nav["top"] >= target_window["top"] - _EPS
            and bottom_nav["bottom"] <= target_window["bottom"] + _EPS
        )
    if top_bar is not None and bottom_nav is not None:
        overlaps["top_bar_bottom_nav"] = overlap_height(top_bar, bottom_nav)
        checks["no_bar_overlap"] = overlaps["top_bar_bottom_nav"] <= _EPS

    # 修复前朴素排版：顶栏贴屏幕顶、底栏贴屏幕底，完全无视安全区
    naive_top = make_rect(target_window["left"], target_window["top"],
                          target_window["right"], target_window["top"] + top_h)
    naive_bottom = make_rect(target_window["left"], target_window["bottom"] - nav_h,
                              target_window["right"], target_window["bottom"])
    naive_overlaps = {
        "naive_top_bar_status": overlap_height(naive_top, system_top) if system_top else 0.0,
        "naive_bottom_nav_system_nav": overlap_height(naive_bottom, system_bottom) if system_bottom else 0.0,
    }

    return {
        "mode": mode,
        "nav_inset_bottom": nav_bottom,
        "window": target_window,
        "insets": insets,
        "fixed": {
            "top_bar": top_bar,
            "bottom_nav": bottom_nav,
            "content_viewport": laid["viewport"],
            "safe_rect": laid["safe_rect"],
            "overlaps_px": overlaps,
            "checks": checks,
            "all_clear": all(checks.values()),
            "bottom_nav_bottom_plus_inset": (
                bottom_nav["bottom"] + insets["bottom"] if bottom_nav else None
            ),
        },
        "naive": {
            "top_bar": naive_top,
            "bottom_nav": naive_bottom,
            "overlaps_px": naive_overlaps,
            "top_bar_invades_safe_area": naive_overlaps["naive_top_bar_status"] > _EPS,
            "bottom_nav_invades_safe_area": naive_overlaps["naive_bottom_nav_system_nav"] > _EPS,
        },
    }


def _safe_area_scenario(cfg: Mapping[str, Any]) -> dict[str, Any]:
    c = _alias_config(SAFE_AREA_DEFAULTS, cfg, {
        **_GEOM_ALIASES,
        "app_top_bar_height": ("top_bar_height", "top_bar", "title_bar_height"),
        "app_bottom_nav_height": ("bottom_nav_height", "nav_height", "bottom_bar_height", "tab_bar_height"),
        "gesture_nav_inset_bottom": ("gesture_bottom", "gesture_inset", "gesture_nav"),
    })
    three_button = _safe_area_mode_result("fullscreen", c["nav_inset_bottom"], c)
    gesture = _safe_area_mode_result("fullscreen", c["gesture_nav_inset_bottom"], c)
    split_top = _safe_area_mode_result("split-top", c["nav_inset_bottom"], c)
    split_bottom = _safe_area_mode_result("split-bottom", c["nav_inset_bottom"], c)

    # 分屏 inset 派发正确性：上窗 bottom inset=0、下窗 top inset=0
    dispatch_ok = (
        split_top["insets"]["bottom"] <= _EPS
        and split_top["insets"]["top"] == c["status_inset_top"]
        and split_bottom["insets"]["top"] <= _EPS
        and split_bottom["insets"]["bottom"] == c["nav_inset_bottom"]
    )
    fixed_all_clear = all([
        three_button["fixed"]["all_clear"],
        gesture["fixed"]["all_clear"],
        split_top["fixed"]["all_clear"],
        split_bottom["fixed"]["all_clear"],
    ])
    naive_demonstrated = (
        three_button["naive"]["top_bar_invades_safe_area"]
        and three_button["naive"]["bottom_nav_invades_safe_area"]
    )
    # 三键模式下底栏底边 + 系统导航 inset 恰好等于屏幕高
    identity = abs(
        three_button["fixed"]["bottom_nav_bottom_plus_inset"] - c["screen_height"]
    ) <= _EPS

    ok = bool(fixed_all_clear and dispatch_ok and naive_demonstrated and identity)
    return {
        "ok": ok,
        "fix": "safe_area",
        "mechanism": (
            "app bars are laid out inside the dispatched safe-area insets: the top "
            "bar starts below the status inset and the bottom navigation ends above "
            "the navigation-bar inset; in split mode insets are dispatched per "
            "window (status to the top pane, navigation to the bottom pane); gesture "
            "and 3-button nav use their respective inset values"
        ),
        "device": {"width": c["screen_width"], "height": c["screen_height"], "density": DENSITY},
        "modes": {
            "fullscreen_three_button": three_button,
            "fullscreen_gesture": gesture,
            "split_top_pane": split_top,
            "split_bottom_pane": split_bottom,
        },
        "inset_dispatch": {
            "rule": "insets are intersected with / dispatched to each window bounds",
            "split_top_insets": split_top["insets"],
            "split_bottom_insets": split_bottom["insets"],
            "correct": dispatch_ok,
        },
        "summary": {
            "fixed_max_overlap_px": max(
                max(m["fixed"]["overlaps_px"].values(), default=0.0)
                for m in (three_button, gesture, split_top, split_bottom)
            ),
            "naive_three_button_top_overlap_px":
                three_button["naive"]["overlaps_px"]["naive_top_bar_status"],
            "naive_three_button_bottom_overlap_px":
                three_button["naive"]["overlaps_px"]["naive_bottom_nav_system_nav"],
            "bottom_nav_identity_holds": identity,
        },
        "proof": {
            "all_fixed_layouts_clear_safe_area": fixed_all_clear,
            "split_insets_dispatched_per_window": dispatch_ok,
            "naive_layout_overlaps_system_bars": naive_demonstrated,
        },
    }


def mwv_safe_area(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """场景：底部导航按安全区排版，覆盖三键/手势/分屏三种情形。"""
    cfg = _config_from_seed(seed, kwargs)
    if args and isinstance(args[0], Mapping):
        cfg.update(dict(args[0]))
    return _safe_area_scenario(cfg)


# --------------------------------------------------------------------------- #
#  统一时间线与重放机器（供 build / audit / replay 使用）
# --------------------------------------------------------------------------- #


def _default_timeline() -> list[dict[str, Any]]:
    """一条覆盖六类机制的确定性事件时间线。"""
    events: list[dict[str, Any]] = [
        {"type": "device", "width": SCREEN_WIDTH, "height": SCREEN_HEIGHT, "density": DENSITY},
        {"type": "form_start", "form": "feedback-form",
         "fields": [dict(f) for f in DEFAULT_FORM_FIELDS], "focus": "note"},
    ]
    for f in DEFAULT_FORM_FIELDS:
        events.append({"type": "form_edit", "form": "feedback-form",
                       "field": f["name"], "value": f["value"]})
    events.append({"type": "form_focus", "form": "feedback-form", "field": "note"})
    for mode in ("fullscreen", "split-bottom", "fullscreen", "split-bottom",
                 "split-bottom-ratio-0.4", "fullscreen", "split-bottom", "fullscreen"):
        events.append({"type": "config_change", "mode": mode})
    events.append({"type": "ime_show", "window": "bottom", "height": IME_DEFAULTS["ime_height"],
                   "caret_top": IME_DEFAULTS["caret_top"],
                   "caret_bottom": IME_DEFAULTS["caret_bottom"],
                   "content_height": IME_DEFAULTS["content_height"],
                   "margin": IME_DEFAULTS["margin"]})
    events.append({"type": "player_acquire", "window": SINGLETON_DEFAULTS["window_a"]})
    events.append({"type": "player_acquire", "window": SINGLETON_DEFAULTS["window_b"]})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_a"], "action": "play"})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_b"], "action": "play"})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_a"], "action": "tick", "dt": 10})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_b"], "action": "tick", "dt": 10})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_a"], "action": "pause"})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_a"], "action": "tick", "dt": 10})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_b"], "action": "tick", "dt": 10})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_a"], "action": "tick", "dt": 5})
    events.append({"type": "player_action", "window": SINGLETON_DEFAULTS["window_b"], "action": "tick", "dt": 5})
    events.append({"type": "resize_drag", "frames": 60, "events_per_frame": 5,
                   "ratio_from": 0.50, "ratio_to": 0.30, "list_items": 48})
    events.append({"type": "safe_area", "nav_mode": "three_button"})
    events.append({"type": "safe_area", "nav_mode": "gesture"})
    return events


def _replay_timeline(events: Any) -> dict[str, Any]:
    """把统一事件流重放到一个最小状态机，产出最终快照（纯函数、确定性）。"""
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
        events = []
    state: dict[str, Any] = {
        "device": {"width": SCREEN_WIDTH, "height": SCREEN_HEIGHT, "density": DENSITY},
        "form_fields": {}, "form_focus": None, "form_cursor": 0, "recreations": 0,
        "ime": None, "players": {}, "frame_merge": None, "safe_modes": [],
        "ignored": 0, "event_count": 0,
    }
    for ev in events:
        if not isinstance(ev, Mapping):
            state["ignored"] += 1
            continue
        state["event_count"] += 1
        etype = ev.get("type")
        if etype == "device":
            state["device"] = {"width": _num(ev.get("width"), SCREEN_WIDTH),
                               "height": _num(ev.get("height"), SCREEN_HEIGHT),
                               "density": _num(ev.get("density"), DENSITY)}
        elif etype == "form_start":
            fields = ev.get("fields", [])
            if isinstance(fields, Sequence):
                for f in fields:
                    if isinstance(f, Mapping):
                        state["form_fields"][str(f.get("name"))] = str(f.get("value", ""))
            state["form_focus"] = ev.get("focus")
            state["form_cursor"] = len(state["form_fields"].get(str(ev.get("focus")), ""))
        elif etype == "form_edit":
            state["form_fields"][str(ev.get("field"))] = str(ev.get("value", ""))
            if state["form_focus"] == ev.get("field"):
                state["form_cursor"] = len(str(ev.get("value", "")))
        elif etype == "form_focus":
            state["form_focus"] = ev.get("field")
            state["form_cursor"] = len(state["form_fields"].get(str(ev.get("field")), ""))
        elif etype == "config_change":
            state["recreations"] += 1  # 重建发生，但 form_fields 不被清空
        elif etype == "ime_show":
            dev = state["device"]
            panes = split_panes(dev["width"], dev["height"], 0.5, DIVIDER_HEIGHT)
            ime_h = _num(ev.get("height"), 0.0)
            ime_rect = make_rect(0, dev["height"] - ime_h, dev["width"], dev["height"])
            strip = visible_strip(panes["bottom"], ime_rect)
            avoid = resolve_caret_scroll(
                caret_top=ev.get("caret_top", 0), caret_bottom=ev.get("caret_bottom", 0),
                viewport_height=strip["visible_height"],
                content_height=ev.get("content_height", strip["visible_height"]),
                margin=ev.get("margin", 0),
            )
            state["ime"] = {"visible_height": strip["visible_height"],
                            "scroll_target": avoid["scroll_target"],
                            "caret_visible": avoid["caret_visible"],
                            "margin_ok": avoid["margin_ok"]}
        elif etype in ("player_acquire", "player_action"):
            wid = str(ev.get("window", "?"))
            player = state["players"].setdefault(wid, {"state": "idle", "position": 0.0})
            action = ev.get("action", "acquire")
            if action == "play":
                player["state"] = "playing"
            elif action == "pause":
                if player["state"] == "playing":
                    player["state"] = "paused"
            elif action == "tick" and player["state"] == "playing":
                player["position"] = round(player["position"] + _num(ev.get("dt"), 0.0), 6)
        elif etype == "resize_drag":
            cfg = _with_defaults(FRAME_MERGE_DEFAULTS, ev)
            res = _frame_merge_scenario(cfg)
            state["frame_merge"] = {
                "raw_events": res["stream"]["raw_resize_events"],
                "recomputes_coalesced": res["coalesced"]["recompute_count"],
                "dropped_frames_naive": res["naive"]["dropped_frames"],
                "dropped_frames_coalesced": res["coalesced"]["dropped_frames"],
                "final_matches_last": res["correctness"]["final_bounds_matches_last_event"],
            }
        elif etype == "safe_area":
            mode = str(ev.get("nav_mode", "three_button"))
            nav_bottom = GESTURE_NAV_INSET_BOTTOM if mode == "gesture" else NAV_BAR_INSET_BOTTOM
            r = _safe_area_mode_result("fullscreen", nav_bottom, SAFE_AREA_DEFAULTS)
            state["safe_modes"].append({"nav_mode": mode, "all_clear": r["fixed"]["all_clear"]})
        else:
            state["ignored"] += 1

    state["invariants_ok"] = bool(
        len(state["form_fields"]) == len(DEFAULT_FORM_FIELDS)
        and state["recreations"] == 8
        and state["ime"] is not None and state["ime"]["caret_visible"] and state["ime"]["margin_ok"]
        and state["players"].get(SINGLETON_DEFAULTS["window_a"], {}).get("state") == "paused"
        and state["players"].get(SINGLETON_DEFAULTS["window_b"], {}).get("state") == "playing"
        and state["frame_merge"] is not None
        and state["frame_merge"]["recomputes_coalesced"] == 60
        and state["frame_merge"]["dropped_frames_coalesced"] == 0
        and all(m["all_clear"] for m in state["safe_modes"])
    )
    return state


# --------------------------------------------------------------------------- #
#  场景组装与九个基础设施入口
# --------------------------------------------------------------------------- #


def _build_scene(seed: Any = 1, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """构造覆盖全部六项修复的完整确定性场景。"""
    seed_value = seed if isinstance(seed, (int, float)) and not isinstance(seed, bool) else 1
    base_cfg: dict[str, Any] = {"seed": seed_value}
    if config:
        base_cfg.update(dict(config))

    fixes = {
        "usable_height": mwv_usable_height(base_cfg),
        "form_retain": mwv_form_retain(base_cfg),
        "ime_inset": mwv_ime_inset(base_cfg),
        "singleton_scope": mwv_singleton_scope(base_cfg),
        "frame_merge": mwv_frame_merge(base_cfg),
        "safe_area": mwv_safe_area(base_cfg),
    }
    timeline = _default_timeline()
    replay_snapshot = _replay_timeline(timeline)
    return {
        "kind": "pairwise-multiwindow-resize",
        "seed": seed_value,
        "config": base_cfg,
        "device": {"width": SCREEN_WIDTH, "height": SCREEN_HEIGHT, "density": DENSITY},
        "fixes": fixes,
        "timeline": timeline,
        "replay_snapshot": replay_snapshot,
    }


def _resolve_scene(seed: Any, scene: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(scene, Mapping):
        if "scene" in scene and isinstance(scene["scene"], Mapping):
            return dict(scene["scene"])
        if "fixes" in scene:
            return dict(scene)
    kw_scene = kwargs.get("scene")
    if isinstance(kw_scene, Mapping):
        if "scene" in kw_scene and isinstance(kw_scene["scene"], Mapping):
            return dict(kw_scene["scene"])
        if "fixes" in kw_scene:
            return dict(kw_scene)
    if isinstance(seed, Mapping) and "fixes" in seed:
        return dict(seed)
    seed_value = seed if isinstance(seed, (int, float)) and not isinstance(seed, bool) else 1
    cfg = seed if isinstance(seed, Mapping) else None
    return _build_scene(seed_value, cfg)


def load_multiwindow(seed: Any = 1, source: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """加载并归一化多窗口场景配置；接受标量 seed / Mapping / JSON 字符串 / 事件序列。"""
    effective = source if source is not None else seed
    input_type = type(effective).__name__
    config: dict[str, Any] = {}
    raw_events: list[Any] | None = None

    if isinstance(effective, Mapping):
        config.update(dict(effective))
    elif isinstance(effective, (bytes, bytearray)):
        effective = bytes(effective).decode("utf-8", "replace")
    if isinstance(effective, str):
        try:
            parsed = json.loads(effective)
        except (TypeError, ValueError):
            config["raw_text"] = effective
        else:
            if isinstance(parsed, Mapping):
                config.update(dict(parsed))
            elif isinstance(parsed, Sequence):
                raw_events = list(parsed)
            else:
                config["seed"] = parsed
    elif isinstance(effective, Sequence) and not isinstance(effective, (str, bytes, bytearray)):
        raw_events = list(effective)
    elif isinstance(effective, (int, float)) and not isinstance(effective, bool):
        config["seed"] = effective
    elif effective is not None:
        config["source_repr"] = repr(effective)

    if kwargs.get("config") and isinstance(kwargs["config"], Mapping):
        config.update(dict(kwargs["config"]))
    seed_value = config.get("seed", 1)
    return {
        "ok": True,
        "loaded": True,
        "kind": "pairwise-multiwindow-resize",
        "input_type": input_type,
        "seed": seed_value if isinstance(seed_value, (int, float)) else 1,
        "config": config,
        "event_count": len(raw_events) if raw_events is not None else config.get("event_count", 0),
        "events": raw_events,
        "entry_count": len(__all__),
    }


def build_multiwindow(seed: Any = 1, config: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """构造覆盖六项修复的完整确定性场景（所有子场景均已执行并附证据）。"""
    if isinstance(seed, Mapping) and config is None:
        config = seed
        seed = config.get("seed", 1)
    if config is None and isinstance(kwargs.get("config"), Mapping):
        config = kwargs["config"]
    scene = _build_scene(seed if not isinstance(seed, Mapping) else seed.get("seed", 1),
                         config if isinstance(config, Mapping) else None)
    return {
        "ok": True,
        "built": True,
        "kind": "pairwise-multiwindow-resize",
        "seed": scene["seed"],
        "scene": scene,
        "summary": {
            "fixes": list(scene["fixes"].keys()),
            "all_fixes_ok": all(r["ok"] for r in scene["fixes"].values()),
            "timeline_events": len(scene["timeline"]),
            "replay_invariants_ok": scene["replay_snapshot"]["invariants_ok"],
        },
    }


def _ascii_render(scene: Mapping[str, Any]) -> str:
    """把关键几何渲染成确定性的 ASCII 布局图（分屏 + 安全区 + 列表视口）。"""
    r1 = scene["fixes"]["usable_height"]
    r6 = scene["fixes"]["safe_area"]["modes"]["split_bottom_pane"]
    lines = [
        "pairwise-multiwindow-resize layout (units=px @density3)",
        "+--------------------------------------------------------------+",
        f"| screen {SCREEN_WIDTH:.0f}x{SCREEN_HEIGHT:.0f}  split ratio=0.50             |",
        "| [top pane] 0..1176  status inset top=72 (dispatched to top)  |",
        "|   top app bar 72..240 (safe-area)                            |",
        "|------------------- divider 1176..1224 -----------------------|",
        "| [bottom pane] 1224..2400  nav inset bottom=144               |",
        f"|   list viewport {r1['content_viewport']['top']:.0f}.."
        f"{r1['content_viewport']['bottom']:.0f}  usable_height={r1['usable_height']:.0f}      |",
        f"|   last item after scroll-end screen bottom="
        f"{r1['last_item_fixed']['rect_screen']['bottom']:.0f} "
        f"clearance={r1['last_item_fixed']['clearance_to_nav_px']:.0f}px        |",
        f"|   app bottom nav {r1['app_bottom_nav_rect']['top']:.0f}.."
        f"{r1['app_bottom_nav_rect']['bottom']:.0f} (above system nav)   |",
        f"|   system nav inset {r1['system_nav_rect']['top']:.0f}.."
        f"{r1['system_nav_rect']['bottom']:.0f}                     |",
        "+--------------------------------------------------------------+",
        f"| safe-area split bottom nav fixed all_clear="
        f"{r6['fixed']['all_clear']}                                        |",
    ]
    return "\n".join(lines)


def render_multiwindow(seed: Any = 1, scene: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """把场景渲染为确定性的布局树与文本摘要（不依赖任何 UI 框架）。"""
    resolved = _resolve_scene(seed, scene, kwargs)
    text = _ascii_render(resolved)
    r1 = resolved["fixes"]["usable_height"]
    layout_tree = [
        {"role": "screen", "rect": resolved["device"]},
        {"role": "split_divider", "rect": r1["split"]["divider"]},
        {"role": "top_window", "rect": r1["split"]["top_window"]},
        {"role": "bottom_window", "rect": r1["window"]},
        {"role": "content_viewport", "rect": r1["content_viewport"],
         "usable_height": r1["usable_height"]},
        {"role": "app_bottom_nav", "rect": r1["app_bottom_nav_rect"]},
        {"role": "system_nav_bar", "rect": r1["system_nav_rect"]},
        {"role": "last_list_item", "rect": r1["last_item_fixed"]["rect_screen"],
         "visible": r1["last_item_fixed"]["fully_visible"]},
    ]
    return {
        "ok": True,
        "rendered": True,
        "format": "dict+ascii",
        "text": text,
        "line_count": len(text.splitlines()),
        "layout_tree": layout_tree,
        "rendered_fixes": {name: bool(r["ok"]) for name, r in resolved["fixes"].items()},
    }


def validate_multiwindow(seed: Any = 1, scene: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """校验场景的全部不变量：六修复证据 + 几何恒等式 + 重放快照。"""
    resolved = _resolve_scene(seed, scene, kwargs)
    checks: list[dict[str, Any]] = []
    errors: list[str] = []

    for name, result in resolved["fixes"].items():
        passed = bool(result.get("ok"))
        checks.append({"id": f"fix_{name}", "passed": passed,
                       "detail": result.get("mechanism", "")[:120]})
        if not passed:
            errors.append(f"修复场景 {name} 的 ok 断言未通过")

    r1 = resolved["fixes"]["usable_height"]
    expected_vh = (r1["window_height"] - r1["inset_bottom"]
                   - r1["app_bottom_nav_height"])
    geom_ok = abs(r1["usable_height"] - expected_vh) <= _EPS
    checks.append({"id": "usable_height_formula", "passed": geom_ok,
                   "detail": f"{r1['usable_height']} == {expected_vh}"})
    if not geom_ok:
        errors.append("可用高度公式不成立")

    r6 = resolved["fixes"]["safe_area"]
    safe_ok = r6["proof"]["all_fixed_layouts_clear_safe_area"]
    checks.append({"id": "safe_area_no_overlap", "passed": bool(safe_ok), "detail": "所有固定布局与系统栏零重叠"})
    if not safe_ok:
        errors.append("安全区排版存在重叠")

    snap = resolved.get("replay_snapshot", {})
    replay_ok = bool(snap.get("invariants_ok"))
    checks.append({"id": "timeline_replay_invariants", "passed": replay_ok,
                   "detail": f"events={snap.get('event_count')}"})
    if not replay_ok:
        errors.append("统一时间线重放不变量不成立")

    return {
        "ok": not errors,
        "valid": not errors,
        "errors": errors,
        "checks": checks,
        "check_count": len(checks),
    }


def metrics_multiwindow(seed: Any = 1, scene: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """汇总六项修复相关的全部数值指标（扁平、JSON 安全、可跨运行比较）。"""
    resolved = _resolve_scene(seed, scene, kwargs)
    f = resolved["fixes"]
    r1, r2, r3, r4, r5, r6 = (f["usable_height"], f["form_retain"], f["ime_inset"],
                               f["singleton_scope"], f["frame_merge"], f["safe_area"])
    snap = resolved.get("replay_snapshot", {})
    return {
        "ok": True,
        "seed": resolved.get("seed", 1),
        "screen_width": SCREEN_WIDTH,
        "screen_height": SCREEN_HEIGHT,
        "density": DENSITY,
        # 修复 1
        "usable_height_fixed": r1["usable_height"],
        "window_height_split": r1["window_height"],
        "inset_bottom": r1["inset_bottom"],
        "app_bottom_nav_height": r1["app_bottom_nav_height"],
        "list_last_item_clearance_px": r1["last_item_fixed"]["clearance_to_nav_px"],
        "nav_content_overlap_fixed_px": r1["fixed"]["nav_content_overlap_px"],
        "nav_content_overlap_naive_px": r1["naive"]["last_item_overlap_nav_px"],
        "last_item_visible_fixed": r1["fixed"]["last_item_visible"],
        # 修复 2
        "form_recreate_count": r2["recreate_count"],
        "form_preserved_transitions": r2["preserved_transitions"],
        "form_field_count": len(r2["field_names"]),
        "form_all_values_preserved": r2["all_values_preserved"],
        "bundle_roundtrip_ok": r2["bundle_roundtrip"]["ok"],
        "naive_form_lost_input": r2["naive"]["lost_input"],
        # 修复 3
        "ime_visible_height": r3["visible"]["visible_height"],
        "ime_inset_in_window": r3["visible"]["ime_inset_in_window"],
        "ime_scroll_delta": r3["avoidance"]["delta"],
        "ime_caret_clearance_after_px": r3["caret_clearance_to_ime_after_px"],
        "ime_top_pane_inset": r3["top_pane_clipping"]["ime_inset_in_window"],
        "ime_naive_input_invisible": r3["naive"]["input_invisible"],
        "ime_boundary_crosses_divider": r3["boundary_stress"]["crosses_divider"],
        # 修复 4
        "player_window_count": len(r4["windows"]),
        "players_distinct_per_window": r4["instance_identity"]["a_distinct_from_b"],
        "player_a_final_state": r4["after_contention"]["A"]["state"],
        "player_b_final_state": r4["after_contention"]["B"]["state"],
        "player_a_position": r4["after_contention"]["A"]["position"],
        "player_b_position": r4["after_contention"]["B"]["position"],
        "player_survives_recreate": r4["recreate"]["same_player_instance"],
        "global_singleton_coupling": r4["naive_global_singleton"]["coupling_demonstrated"],
        # 修复 5
        "resize_raw_events": r5["stream"]["raw_resize_events"],
        "resize_frames": r5["stream"]["frames"],
        "layout_recomputes_naive": r5["naive"]["recompute_count"],
        "layout_recomputes_coalesced": r5["coalesced"]["recompute_count"],
        "resize_events_collapsed": r5["coalesced"]["events_collapsed"],
        "dropped_frames_naive": r5["naive"]["dropped_frames"],
        "dropped_frames_coalesced": r5["coalesced"]["dropped_frames"],
        "frame_max_work_coalesced_ms": r5["coalesced"]["max_work_per_frame_ms"],
        "frame_budget_ms": FRAME_BUDGET_MS,
        "final_bounds_matches_last_event": r5["correctness"]["final_bounds_matches_last_event"],
        # 修复 6
        "safe_nav_inset_three_button": NAV_BAR_INSET_BOTTOM,
        "safe_nav_inset_gesture": GESTURE_NAV_INSET_BOTTOM,
        "safe_fixed_max_overlap_px": r6["summary"]["fixed_max_overlap_px"],
        "safe_naive_top_overlap_px": r6["summary"]["naive_three_button_top_overlap_px"],
        "safe_naive_bottom_overlap_px": r6["summary"]["naive_three_button_bottom_overlap_px"],
        "safe_split_dispatch_correct": r6["inset_dispatch"]["correct"],
        # 流水线
        "timeline_events": len(resolved["timeline"]),
        "replay_event_count": snap.get("event_count", 0),
        "replay_invariants_ok": snap.get("invariants_ok", False),
    }


def audit_multiwindow(seed: Any = 1, scene: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """逐项审计六条修复是否成立，并返回事件轨迹。"""
    resolved = _resolve_scene(seed, scene, kwargs)
    titles = {
        "usable_height": "布局按可用高度：分屏后末项可滚动可见、底栏不重叠内容",
        "form_retain": "表单按状态保留：配置变更重建后字段/焦点/光标不丢",
        "ime_inset": "键盘按可见区域避让：caret 进入可见条带，inset 按窗口求交",
        "singleton_scope": "单例按窗口隔离：两窗口播放器状态独立、重建不换实例",
        "frame_merge": "重算按帧合并：帧内 resize 合并，每帧至多一次布局",
        "safe_area": "导航按安全区排版：顶/底栏避开系统安全区，分屏按窗派发",
    }
    checks = []
    for name, result in resolved["fixes"].items():
        checks.append({
            "id": name,
            "title": titles[name],
            "passed": bool(result.get("ok")),
            "evidence": result.get("proof", {}),
            "mechanism": result.get("mechanism", ""),
        })
    failed = [c["id"] for c in checks if not c["passed"]]
    type_counts: dict[str, int] = {}
    for ev in resolved["timeline"]:
        t = ev.get("type", "?") if isinstance(ev, Mapping) else "?"
        type_counts[t] = type_counts.get(t, 0) + 1
    return {
        "ok": not failed,
        "passed": not failed,
        "failed": failed,
        "checks": checks,
        "event_trail": resolved["timeline"],
        "event_type_counts": type_counts,
        "replay_snapshot": resolved.get("replay_snapshot", {}),
    }


def fallback_multiwindow(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """降级与健壮性：畸形输入/极端几何/空帧/损坏 bundle 下安全收敛，绝不抛异常。"""
    cases: dict[str, Any] = {}

    # 1. 非法矩形归一化与钳制
    try:
        bad = rect_of({"width": -100, "height": -200})
        garbage = rect_of("not-a-rect")
        cases["rect_clamp"] = {"ok": bad["width"] == 0 and bad["height"] == 0
                               and garbage["width"] > 0, "bad": bad, "garbage": garbage}
    except Exception as exc:  # noqa: BLE001
        cases["rect_clamp"] = {"ok": False, "error": repr(exc)}

    # 2. 零尺寸设备几何不产生负高度
    try:
        panes0 = split_panes(0, 0, 0.5, DIVIDER_HEIGHT)
        laid0 = layout_available(panes0["bottom"], make_insets(top=0, bottom=144),
                                 bottom_nav_h=132)
        cases["zero_geometry"] = {"ok": laid0["usable_height"] >= 0,
                                  "usable_height": laid0["usable_height"]}
    except Exception as exc:  # noqa: BLE001
        cases["zero_geometry"] = {"ok": False, "error": repr(exc)}

    # 3. resize 风暴 + 单次 flush：只重算一次且取最新
    try:
        mc = FrameCoalescer()
        for i in range(100):
            mc.on_resize(make_rect(0, 1000 + i, 1080, 2400))
        rec = mc.flush(frame_id=0)
        mc.flush(frame_id=1)
        cases["frame_storm_drain"] = {
            "ok": mc.raw_events == 100 and mc.recompute_count == 1
            and rec is not None and rec["bounds"]["top"] == 1099,
            "raw": mc.raw_events, "recomputes": mc.recompute_count,
            "applied_top": rec["bounds"]["top"] if rec else None,
        }
    except Exception as exc:  # noqa: BLE001
        cases["frame_storm_drain"] = {"ok": False, "error": repr(exc)}

    # 4. 未知窗口惰性创建隔离播放器；release 后重建
    try:
        reg = WindowScopedPlayerRegistry()
        p1 = reg.acquire("window-unknown-1")
        p2 = reg.acquire("window-unknown-2")
        same = reg.acquire("window-unknown-1") is p1
        reg.release("window-unknown-1")
        p1b = reg.acquire("window-unknown-1")
        cases["registry_lazy_isolation"] = {
            "ok": p1 is not p2 and same and p1b is not p1 and p1b.state == "idle",
        }
    except Exception as exc:  # noqa: BLE001
        cases["registry_lazy_isolation"] = {"ok": False, "error": repr(exc)}

    # 5. 损坏 bundle 安全恢复，之后仍可编辑
    try:
        keeper = FormKeeper()
        restored = keeper.restore_bundle({"fields": "corrupt", "cursor": "x", "revision": None})
        keeper.edit("restored-form", "name", "新输入")
        cases["corrupt_bundle"] = {
            "ok": restored["fields"] == {} and keeper.forms["restored-form"]["fields"]["name"] == "新输入",
            "restored": restored,
        }
    except Exception as exc:  # noqa: BLE001
        cases["corrupt_bundle"] = {"ok": False, "error": repr(exc)}

    # 6. inset 服务不可用时按密度估算兜底（24dp 状态栏 / 48dp 导航栏）
    try:
        density = _num(kwargs.get("density"), DENSITY)
        fallback_insets = make_insets(top=24 * density, bottom=48 * density)
        cases["inset_density_fallback"] = {
            "ok": abs(fallback_insets["top"] - STATUS_BAR_INSET_TOP) <= _EPS
            and abs(fallback_insets["bottom"] - NAV_BAR_INSET_BOTTOM) <= _EPS,
            "insets": fallback_insets,
        }
    except Exception as exc:  # noqa: BLE001
        cases["inset_density_fallback"] = {"ok": False, "error": repr(exc)}

    all_ok = all(bool(case.get("ok")) for case in cases.values())
    return {
        "ok": all_ok,
        "fallback": True,
        "mechanism": (
            "all primitives clamp/coerce malformed input; coalescer drains pending "
            "resize on flush; registry lazily creates isolated window players; "
            "corrupt state bundles degrade to an empty form; missing insets fall "
            "back to density-based system bar estimates"
        ),
        "cases": cases,
        "passed_cases": sum(1 for c in cases.values() if c.get("ok")),
        "total_cases": len(cases),
    }


def determinism_multiwindow(seed: Any = 1, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """同一种子独立构造两次完整场景，所有输出必须完全一致。"""
    seed_value = seed if isinstance(seed, (int, float)) and not isinstance(seed, bool) else 1
    run1 = build_multiwindow(seed_value)
    run2 = build_multiwindow(seed_value)
    m1 = metrics_multiwindow(seed_value)
    m2 = metrics_multiwindow(seed_value)
    a = _canonical_json(run1)
    b = _canonical_json(run2)
    ma = _canonical_json(m1)
    mb = _canonical_json(m2)
    equal = a == b and ma == mb
    return {
        "ok": equal,
        "deterministic": equal,
        "equal": equal,
        "seed": seed_value,
        "build_signature_length": len(a),
        "metrics_signature_length": len(ma),
        "build_equal": a == b,
        "metrics_equal": ma == mb,
        "mechanism": "injected constants/logical geometry only; no wall clock, no randomness, no object identity in output",
    }


def replay_multiwindow(seed: Any = 1, events: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """重放事件流：默认重放内置统一时间线并与构建快照核对；也接受自定义事件序列。"""
    custom_events = events if events is not None else kwargs.get("events")
    if custom_events is None and isinstance(seed, Sequence) and not isinstance(seed, (str, bytes, bytearray)):
        custom_events = seed
        seed_value = 1
    else:
        seed_value = seed if isinstance(seed, (int, float)) and not isinstance(seed, bool) else 1

    if custom_events is None:
        built = build_multiwindow(seed_value)
        scene = built["scene"]
        replayed = _replay_timeline(scene["timeline"])
        matches = _canonical_json(replayed) == _canonical_json(scene["replay_snapshot"])
        return {
            "ok": matches and bool(replayed["invariants_ok"]),
            "replayed": True,
            "source": "built_in_timeline",
            "replayed_events": replayed["event_count"],
            "matches_built_snapshot": matches,
            "snapshot": replayed,
            "mechanism": "event-sourced replay of the unified multi-window timeline",
        }

    replayed = _replay_timeline(custom_events)
    return {
        "ok": True,
        "replayed": True,
        "source": "caller_events",
        "replayed_events": replayed["event_count"],
        "ignored_events": replayed["ignored"],
        "snapshot": replayed,
        "mechanism": "tolerant replay of caller-supplied typed events",
    }
