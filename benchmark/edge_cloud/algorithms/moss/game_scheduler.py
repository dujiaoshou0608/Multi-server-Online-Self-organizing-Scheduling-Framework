# benchmark/edge/algorithms/moss/game_scheduler.py

import numpy as np


class GameScheduler:
    """
    势博弈调度器
    实现 FIP 收敛
    """

    def __init__(self, V):
        self.V = V

    def compute_cost(self, task, server, cpu_alloc, virtual_queues):

        compute_delay = task.cpu / max(cpu_alloc, 1e-6)
        trans_delay = task.bandwidth / max(server.capacity[2], 1e-6)
        queue_penalty = np.dot(virtual_queues, task.get_resource_vector())

        return compute_delay + trans_delay + self.V * queue_penalty

    def best_response(self, task, servers, cpu_alloc_map, virtual_queues):

        best_server = None
        best_cost = float("inf")

        for sid, server in enumerate(servers):

            if not server.can_allocate(task):
                continue

            cpu_alloc = cpu_alloc_map.get((sid, task.idx), 1e-3)

            cost = self.compute_cost(
                task,
                server,
                cpu_alloc,
                virtual_queues
            )

            if cost < best_cost:
                best_cost = cost
                best_server = sid

        return best_server, best_cost