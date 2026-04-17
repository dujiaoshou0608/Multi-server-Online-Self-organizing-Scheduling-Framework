# benchmark/edge/algorithms/moss/resource_allocator.py

import numpy as np


class ResourceAllocator:
    """
    解析闭式解版本（论文KKT等价）
    """

    def optimize(self, tasks, capacity):

        if len(tasks) == 0:
            return {}

        total_cpu = capacity[0]

        # 取 sqrt(C_i)
        weights = np.array([np.sqrt(t.cpu) for t in tasks])

        sum_weights = np.sum(weights)

        if sum_weights == 0:
            return {}

        allocation = total_cpu * weights / sum_weights

        result = {}
        for i, task in enumerate(tasks):
            result[task.idx] = allocation[i]

        return result