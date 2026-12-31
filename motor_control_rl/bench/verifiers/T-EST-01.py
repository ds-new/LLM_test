"""T-EST-01 独立物理校验入口。"""
from verifiers.common import verify_task

def verify(submission: dict) -> dict:
    return verify_task("T-EST-01", submission)
