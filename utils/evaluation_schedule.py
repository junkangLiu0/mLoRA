"""One-based task evaluation schedule shared by training and reporting."""


def should_evaluate_task(task, total_tasks, interval):
    if interval < 1:
        raise ValueError('eval_interval must be >= 1')
    return task == 1 or task == total_tasks or task % interval == 0
