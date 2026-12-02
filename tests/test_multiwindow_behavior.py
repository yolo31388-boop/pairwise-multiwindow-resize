"""六项多窗口修复的深度行为测试。

仓库自带的 ``test_multiwindow.py`` 只做 ``fn(1) is not None`` 契约检查；
本文件对 ``mobile.multiwindow`` 的六个修复场景与九条流水线入口做
属性级断言，任何一条修复回退都会在这里失败。
"""

from __future__ import annotations

import json

import pytest

import mobile.multiwindow as mod

ENTRIES = [
    "mwv_usable_height", "mwv_form_retain", "mwv_ime_inset",
    "mwv_singleton_scope", "mwv_frame_merge", "mwv_safe_area",
    "load_multiwindow", "build_multiwindow", "render_multiwindow",
    "validate_multiwindow", "metrics_multiwindow", "audit_multiwindow",
    "fallback_multiwindow", "determinism_multiwindow", "replay_multiwindow",
]


@pytest.mark.parametrize("name", ENTRIES)
def test_all_entries_return_ok_dict(name):
    result = getattr(mod, name)(1)
    assert isinstance(result, dict)
    assert result.get("ok") is True, f"{name}(1) 未返回 ok=True: {result}"


@pytest.mark.parametrize("seed", [1, 2, 3, 7, 42])
def test_scenarios_stable_across_seeds(seed):
    for name in ENTRIES[:6]:
        result = getattr(mod, name)(seed)
        assert result["ok"] is True


def test_results_are_json_safe():
    for name in ENTRIES:
        result = getattr(mod, name)(1)
        json.dumps(result, ensure_ascii=False)  # 不抛异常即可


# --------------------------------------------------------------------------- #
#  修复 1：布局按可用高度
# --------------------------------------------------------------------------- #


def test_usable_height_layout_math_and_last_item():
    r = mod.mwv_usable_height(1)
    assert r["ok"] is True
    assert r["proof"]["canonical_fixture_strong"] is True

    # 下窗：高 1176，扣底部系统导航 inset 144 与应用底栏 132 -> 视口 900
    assert r["window_height"] == 1176.0
    assert r["inset_bottom"] == 144.0
    assert r["app_bottom_nav_height"] == 132.0
    assert r["usable_height"] == 900.0
    assert abs(r["usable_height"] - (r["window_height"] - r["inset_bottom"]
                                    - r["app_bottom_nav_height"])) < 1e-9
    # 上窗只拿状态栏 inset：1176 - 72 = 1104
    assert r["top_pane_usable_height"] == 1104.0

    fixed_last = r["last_item_fixed"]
    assert fixed_last["fully_visible"] is True
    assert fixed_last["overlap_nav_px"] == 0.0
    assert fixed_last["clearance_to_nav_px"] == 24.0
    assert r["fixed"]["nav_system_overlap_px"] == 0.0
    # 末项滚到末尾后的屏幕底边在应用底栏顶边之上 24px
    assert fixed_last["rect_screen"]["bottom"] == 2100.0
    assert r["app_bottom_nav_rect"]["top"] == 2124.0
    assert r["app_bottom_nav_rect"]["bottom"] == 2256.0
    assert r["system_nav_rect"]["top"] == 2256.0

    # 朴素实现对照：末项被悬浮底栏完全盖住（重叠 96px = 整个行高），
    # 底栏还侵入系统导航区 132px
    naive = r["naive"]
    assert naive["last_item_fully_covered_by_nav"] is True
    assert naive["last_item_overlap_nav_px"] == 96.0
    assert naive["nav_overlap_system_px"] == 132.0
    assert r["proof"]["naive_last_item_hidden"] is True


def test_usable_height_accepts_custom_geometry():
    r = mod.mwv_usable_height({"item_count": 5, "app_bottom_nav_height": 120})
    assert r["ok"] is True
    assert r["list"]["item_count"] == 5
    assert r["last_item_fixed"]["fully_visible"] is True


# --------------------------------------------------------------------------- #
#  修复 2：表单按状态保留
# --------------------------------------------------------------------------- #


def test_form_retain_survives_repeated_config_changes():
    r = mod.mwv_form_retain(1)
    assert r["ok"] is True
    assert r["proof"]["canonical_fixture_strong"] is True

    assert r["recreate_count"] == 8
    assert r["preserved_transitions"] == 8
    assert r["all_values_preserved"] is True
    assert r["fields_after"] == {
        "name": "王小明",
        "phone": "13800138",
        "email": "wang@example",
        "note": "分屏切换中填写的草稿，请勿清空",
    }
    assert r["focus"] == "note"
    assert r["cursor"] == len("分屏切换中填写的草稿，请勿清空") == 15
    for t in r["transitions"]:
        assert t["recreated"] is True
        assert t["fields_equal"] and t["focus_equal"] and t["cursor_equal"]

    # bundle 往返（SavedState 等价路径）
    assert r["bundle_roundtrip"]["ok"] is True
    assert r["bundle_roundtrip"]["fields_equal"] is True

    # 朴素页面第一次重建就清空
    assert r["naive"]["lost_input"] is True
    assert all(v == "" for v in r["naive"]["fields_after_first_recreate"].values())


def test_form_retain_accepts_mapping_fields():
    r = mod.mwv_form_retain({"fields": {"title": "草稿标题", "body": "正文"},
                             "transitions": 2})
    assert r["ok"] is True
    assert r["recreate_count"] == 2
    assert r["fields_after"]["title"] == "草稿标题"
    assert r["fields_after"]["body"] == "正文"
    assert r["all_values_preserved"] is True


# --------------------------------------------------------------------------- #
#  修复 3：键盘按可见区域避让
# --------------------------------------------------------------------------- #


def test_ime_inset_avoidance_math():
    r = mod.mwv_ime_inset(1)
    assert r["ok"] is True
    assert r["proof"]["canonical_fixture_strong"] is True

    # IME 高 820 -> 顶边 y=1580；下窗顶边 1224 -> 可见条带高 356
    assert r["ime_rect"]["top"] == 1580.0
    assert r["visible"]["visible_height"] == 356.0
    assert r["visible"]["ime_inset_in_window"] == 820.0

    av = r["avoidance"]
    assert av["scroll_target"] == 476.0
    assert av["delta"] == 476.0
    assert av["caret_visible"] is True
    assert av["margin_ok"] is True
    # 避让后 caret 屏幕底边 = 1556 = IME 顶边 1580 - 边距 24
    assert r["caret_after_fixed_screen"]["bottom"] == 1556.0
    assert r["caret_clearance_to_ime_after_px"] == 24.0

    # 上窗与键盘不相交：窗口级 inset 必须为 0（不能套用整屏键盘高度）
    assert r["top_pane_clipping"]["ime_inset_in_window"] == 0.0
    assert r["top_pane_clipping"]["visible_height"] == 1176.0

    # 朴素整屏平移把输入框推出下窗顶边、被分割线裁剪
    assert r["naive"]["input_invisible"] is True
    assert r["naive"]["pushed_beyond_split_top"] is True
    assert r["naive"]["field_after_screen"]["bottom"] <= 1224.0 + 1e-9

    # 键盘顶边切入分割线带的压力场景被安全处理
    stress = r["boundary_stress"]
    assert stress["crosses_divider"] is True
    assert stress["handled_safely"] is True


def test_ime_inset_custom_keyboard_height():
    r = mod.mwv_ime_inset({"keyboard_height": 700})
    assert r["ok"] is True
    assert r["avoidance"]["caret_visible"] is True
    assert r["avoidance"]["margin_ok"] is True


# --------------------------------------------------------------------------- #
#  修复 4：单例按窗口隔离
# --------------------------------------------------------------------------- #


def test_singleton_scope_per_window_independence():
    r = mod.mwv_singleton_scope(1)
    assert r["ok"] is True
    ident = r["instance_identity"]
    assert ident["a_distinct_from_b"] is True
    assert ident["a_reacquire_same"] is True
    assert ident["b_reacquire_same"] is True

    iso = r["cross_window_isolation"]
    assert iso["a_state"] == "paused"
    assert iso["b_state"] == "playing"
    assert iso["a_paused_b_playing"] is True
    # A: play + tick10 = 10，暂停后两次 tick 不走时（含重建后的 5）
    assert iso["a_position_final"] == 10.0
    # B: play + 10 + 10 + 5 = 25，始终播放
    assert iso["b_position_final"] == 25.0

    # 配置变更重建页面后仍是同一个窗口作用域播放器
    assert r["recreate"]["same_player_instance"] is True
    assert r["recreate"]["state_preserved"] is True
    assert r["recreate"]["position_preserved"] is True

    # 窗口销毁后释放，再次获取得到新实例
    assert r["lifecycle"]["release_b_then_acquire_creates_new"] is True

    # 全局单例对照：A 暂停导致 B 句柄看到 paused
    g = r["naive_global_singleton"]
    assert g["coupling_demonstrated"] is True
    assert g["b_window_stopped_too"] is True
    assert g["state_after_a_pause"] == "paused"


def test_singleton_scope_custom_windows():
    r = mod.mwv_singleton_scope({"windows": ["task-A", "task-B"]})
    assert r["ok"] is True
    assert r["windows"] == ["task-A", "task-B"]
    assert r["cross_window_isolation"]["a_paused_b_playing"] is True


# --------------------------------------------------------------------------- #
#  修复 5：重算按帧合并
# --------------------------------------------------------------------------- #


def test_frame_merge_coalescing_and_frame_budget():
    r = mod.mwv_frame_merge(1)
    assert r["ok"] is True
    assert r["proof"]["canonical_fixture_strong"] is True

    stream = r["stream"]
    assert stream["frames"] == 60
    assert stream["events_per_frame"] == 5
    assert stream["raw_resize_events"] == 300

    assert r["naive"]["recompute_count"] == 300
    assert r["naive"]["dropped_frames"] == 60
    assert r["naive"]["jank"] is True
    assert r["naive"]["max_work_per_frame_ms"] > 16.6667

    coal = r["coalesced"]
    assert coal["recompute_count"] == 60
    assert coal["events_collapsed"] == 240
    assert coal["dropped_frames"] == 0
    assert coal["jank"] is False
    assert coal["max_work_per_frame_ms"] <= 16.6667
    assert coal["recompute_ratio"] == 0.2

    # 合并不改变最终布局：最后一次重算使用最后一个事件的 bounds
    assert r["correctness"]["final_bounds_matches_last_event"] is True
    assert r["correctness"]["every_frame_applies_latest_bounds"] is True
    assert coal["applied_bounds_sequence"][-1] == stream["last_bounds"]

    demo = r["merger_demo"]
    assert demo["recomputes_before_flush"] == 0
    assert demo["recomputes_after_one_flush"] == 1
    assert demo["applied_bounds_are_latest"] is True
    assert demo["empty_flush_adds_recompute"] is True


def test_frame_merge_custom_stream():
    events = [{"frame": 0, "bounds": {"top": 1000, "bottom": 2400}},
              {"frame": 0, "bounds": {"top": 1010, "bottom": 2400}},
              {"frame": 1, "bounds": {"top": 1020, "bottom": 2400}}]
    r = mod.mwv_frame_merge({"events": events, "events_per_frame": 2})
    assert r["ok"] is True
    assert r["stream"]["raw_resize_events"] == 3
    assert r["coalesced"]["recompute_count"] == 2
    assert r["correctness"]["final_bounds_matches_last_event"] is True


# --------------------------------------------------------------------------- #
#  修复 6：导航按安全区排版
# --------------------------------------------------------------------------- #


def test_safe_area_layout_and_dispatch():
    r = mod.mwv_safe_area(1)
    assert r["ok"] is True
    modes = r["modes"]
    for key in ("fullscreen_three_button", "fullscreen_gesture",
                "split_top_pane", "split_bottom_pane"):
        assert modes[key]["fixed"]["all_clear"] is True, key

    tb = modes["fullscreen_three_button"]["fixed"]
    assert tb["top_bar"]["top"] == 72.0
    assert tb["top_bar"]["bottom"] == 240.0
    assert tb["bottom_nav"]["top"] == 2124.0
    assert tb["bottom_nav"]["bottom"] == 2256.0
    assert tb["bottom_nav_bottom_plus_inset"] == 2400.0
    assert tb["overlaps_px"]["bottom_nav_system_nav"] == 0.0
    assert tb["overlaps_px"]["top_bar_status"] == 0.0

    gesture = modes["fullscreen_gesture"]["fixed"]
    assert gesture["bottom_nav"]["bottom"] == 2352.0  # 2400 - 48
    assert gesture["overlaps_px"]["bottom_nav_system_nav"] == 0.0

    dispatch = r["inset_dispatch"]
    assert dispatch["correct"] is True
    assert dispatch["split_top_insets"]["bottom"] == 0.0
    assert dispatch["split_top_insets"]["top"] == 72.0
    assert dispatch["split_bottom_insets"]["top"] == 0.0
    assert dispatch["split_bottom_insets"]["bottom"] == 144.0

    summary = r["summary"]
    assert summary["fixed_max_overlap_px"] == 0.0
    # 朴素排版：顶栏侵入状态栏 72px，底栏侵入系统导航区 132px
    assert summary["naive_three_button_top_overlap_px"] == 72.0
    assert summary["naive_three_button_bottom_overlap_px"] == 132.0
    assert r["proof"]["naive_layout_overlaps_system_bars"] is True


# --------------------------------------------------------------------------- #
#  基础设施流水线
# --------------------------------------------------------------------------- #


def test_load_accepts_loose_inputs():
    assert mod.load_multiwindow(1)["ok"] is True
    assert mod.load_multiwindow({"seed": 5, "ratio": 0.4})["config"]["ratio"] == 0.4
    loaded = mod.load_multiwindow('{"seed": 9}')
    assert loaded["ok"] is True and loaded["seed"] == 9
    assert mod.load_multiwindow([{"type": "device"}])["event_count"] == 1
    assert mod.load_multiwindow("not-json")["config"]["raw_text"] == "not-json"


def test_build_scene_pipeline():
    built = mod.build_multiwindow(1)
    assert built["ok"] is True and built["built"] is True
    assert built["summary"]["all_fixes_ok"] is True
    assert built["summary"]["replay_invariants_ok"] is True
    scene = built["scene"]
    assert set(scene["fixes"]) == {
        "usable_height", "form_retain", "ime_inset",
        "singleton_scope", "frame_merge", "safe_area",
    }
    assert len(scene["timeline"]) >= 20
    assert scene["replay_snapshot"]["invariants_ok"] is True


def test_render_outputs_tree_and_text():
    r = mod.render_multiwindow(1)
    assert r["ok"] is True and r["rendered"] is True
    assert "pairwise-multiwindow-resize" in r["text"]
    roles = {node["role"] for node in r["layout_tree"]}
    assert {"screen", "content_viewport", "app_bottom_nav",
            "system_nav_bar", "last_list_item"} <= roles
    assert all(r["rendered_fixes"].values())


def test_validate_passes_with_no_errors():
    r = mod.validate_multiwindow(1)
    assert r["ok"] is True and r["valid"] is True
    assert r["errors"] == []
    ids = {c["id"] for c in r["checks"]}
    assert {"fix_usable_height", "fix_form_retain", "fix_ime_inset",
            "fix_singleton_scope", "fix_frame_merge", "fix_safe_area",
            "usable_height_formula", "safe_area_no_overlap",
            "timeline_replay_invariants"} <= ids
    assert all(c["passed"] for c in r["checks"])


def test_metrics_match_scene_numbers():
    m = mod.metrics_multiwindow(1)
    assert m["ok"] is True
    assert m["usable_height_fixed"] == 900
    assert m["form_recreate_count"] == 8
    assert m["ime_scroll_delta"] == 476
    assert m["player_a_final_state"] == "paused"
    assert m["player_b_final_state"] == "playing"
    assert m["layout_recomputes_coalesced"] == 60
    assert m["dropped_frames_coalesced"] == 0
    assert m["safe_fixed_max_overlap_px"] == 0
    assert m["replay_invariants_ok"] is True
    json.dumps(m)


def test_audit_lists_six_passed_checks():
    r = mod.audit_multiwindow(1)
    assert r["ok"] is True and r["failed"] == []
    assert len(r["checks"]) == 6
    assert all(c["passed"] for c in r["checks"])
    assert r["event_type_counts"].get("config_change") == 8
    assert r["event_type_counts"].get("resize_drag") == 1


def test_fallback_all_cases_pass():
    r = mod.fallback_multiwindow(1)
    assert r["ok"] is True
    assert r["passed_cases"] == r["total_cases"] == 6
    for case in r["cases"].values():
        assert case["ok"] is True


def test_determinism_across_runs():
    r = mod.determinism_multiwindow(1)
    assert r["ok"] is True and r["deterministic"] is True
    assert r["build_equal"] is True and r["metrics_equal"] is True


def test_replay_default_and_custom_events():
    expected_events = len(mod.build_multiwindow(1)["scene"]["timeline"])
    r = mod.replay_multiwindow(1)
    assert r["ok"] is True
    assert r["matches_built_snapshot"] is True
    assert r["replayed_events"] == expected_events
    assert r["replayed_events"] >= 28

    custom = mod.replay_multiwindow([
        {"type": "config_change", "mode": "fullscreen"},
        {"type": "config_change", "mode": "split-bottom"},
        {"type": "weird_unknown"},
    ])
    assert custom["ok"] is True
    assert custom["snapshot"]["recreations"] == 2
    assert custom["ignored_events"] == 1
