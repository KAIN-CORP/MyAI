from action_policy import requires_confirmation


def test_only_read_only_actions_run_without_confirmation():
    assert not requires_confirmation("get_sysinfo")
    assert not requires_confirmation("get_running_apps")
    for action in ("run_command", "terminal_bg", "code_and_run", "delete_file", "read_file", "shutdown"):
        assert requires_confirmation(action)
