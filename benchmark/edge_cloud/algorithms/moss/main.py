# benchmark/edge/algorithms/moss/main.py

import numpy as np
import os
from .moss_core import MOSSOptimizer


def get_idx_list(task_list, dataset, delay):
    """
    Edge-Cloud MOSS接口

    返回:
        edge_idx_list: list of int
        cloud_idx_list: list of int
    """
    if len(task_list) == 0:
        return [], []

    server_m = int(os.environ.get("EDGE_SERVER_M", 5))

    optimizer = MOSSOptimizer(
        dataset=dataset,
        n_servers=server_m,
        cloud_delay=delay
    )

    edge_idx_list, cloud_idx_list = optimizer.schedule(task_list)

    return edge_idx_list, cloud_idx_list