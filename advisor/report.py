import json

from .optics import Task


def report(task: Task, run: dict, captures: list, priority: str) -> str:
    data = task.model_dump()
    return json.dumps(
        dict(
            requirements=data,
            known=[
                k
                for k, v in data.items()
                if v is not None and k not in task.assumed and k != "assumed"
            ],
            missing=[k for k, v in data.items() if v is None],
            priority=priority,
            **run,
            captures=captures,
            limits="Planar area and thin lens estimates only. Confirm lens data, trigger synchronization, mechanical fit, latency and actual defect visibility.",
            protocol=[
                "Fix focus, pose, gain and exposure. Calibrate in the defect plane.",
                "Capture a baseline and repeat each light trial three times on good and defective parts.",
                "Compare registered ROI contrast, clipping and noise. Repeat at WD endpoints after refocusing.",
                "Validate recall and false calls on independent labelled parts and time the full triggered cycle.",
            ],
        ),
        indent=2,
        allow_nan=False,
    )
