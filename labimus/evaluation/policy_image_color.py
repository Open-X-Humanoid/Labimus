"""Task-scoped policy camera channel contract."""


def policy_image_color(task: str) -> str:
    """Only the historical 109 checkpoint expects BGR; all other tasks use RGB."""
    task_id = str(task).strip().upper()
    if task_id == "109" or task_id.startswith("109-") or task_id.startswith("109_"):
        return "legacy_bgr"
    return "rgb"
