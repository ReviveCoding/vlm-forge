from vlmforge.controller import initial_state


def test_initial_state_has_all_checkpoints() -> None:
    state = initial_state()
    assert list(state["phases"]) == [f"CP{i:02d}" for i in range(10)]
    assert state["current_phase"] == "CP00"
    assert state["protocol_id"]
