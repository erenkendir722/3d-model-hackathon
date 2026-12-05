from app.core.errors import MESSAGES, issue
from app.core.timing import StageTimer


def test_every_code_builds_an_issue() -> None:
    for code in MESSAGES:
        built = issue(code)
        assert built.code == code
        assert built.severity in {"error", "warning"}
        assert len(built.message) > 20


def test_stage_timer_records_stages() -> None:
    timer = StageTimer()
    with timer.stage("io"):
        pass
    assert "io" in timer.timings
    assert timer.elapsed >= timer.timings["io"]
