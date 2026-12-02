import pytest
import mobile.multiwindow as mod

CASES = [
    ("mwv_usable_height", (1,)),
    ("mwv_form_retain", (1,)),
    ("mwv_ime_inset", (1,)),
    ("mwv_singleton_scope", (1,)),
    ("mwv_frame_merge", (1,)),
    ("mwv_safe_area", (1,)),
    ("load_multiwindow", (1,)),
    ("build_multiwindow", (1,)),
    ("render_multiwindow", (1,)),
    ("validate_multiwindow", (1,)),
    ("metrics_multiwindow", (1,)),
    ("audit_multiwindow", (1,)),
    ("fallback_multiwindow", (1,)),
    ("determinism_multiwindow", (1,)),
    ("replay_multiwindow", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
