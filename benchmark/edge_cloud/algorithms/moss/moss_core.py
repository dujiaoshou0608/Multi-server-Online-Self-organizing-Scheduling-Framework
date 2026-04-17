# benchmark/edge/algorithms/moss/moss_core.py

import numpy as np
from .models import Task, Server
from .lyapunov_optimizer import LyapunovOptimizer
from .game_scheduler import GameScheduler
from .resource_allocator import ResourceAllocator


class MOSSOptimizer:

    def __init__(self,
                 dataset="default",
                 n_servers=1,
                 cloud_delay=5,
                 V=1.0,
                 max_time=10000):

        self.dataset = dataset
        self.n_servers = n_servers
        self.cloud_delay = cloud_delay
        self.max_time = max_time
        self.V = V

        self.lyapunov = LyapunovOptimizer(V=V)
        self.resource_allocator = ResourceAllocator()
        self.servers = [Server([1.0,1.0,1.0,1.0]) for _ in range(n_servers)]
        self.scheduler = GameScheduler(V)

    # =========================================
    # 论文级 Joint Optimization 主循环
    # =========================================
    def schedule(self, task_list):

        tasks = [Task(i, task_list[i]) for i in range(len(task_list))]

        edge_output = []
        cloud_output = []

        time = 0
        waiting = tasks.copy()

        while time < self.max_time and (
            waiting or any(s.running_tasks for s in self.servers)
        ):

            # 1️⃣ 更新运行任务
            for server in self.servers:
                server.update_running_tasks()

            # 2️⃣ 更新 Lyapunov 队列
            for server in self.servers:
                self.lyapunov.update_queues(server.get_utilization())

            # 3️⃣ 到达任务
            arrived = [t for t in waiting if t.timestamp <= time]

            # 初始假设全部卸载到云
            assignment = {}

            # ============================
            # FIP 势博弈迭代
            # ============================

            changed = True
            iteration = 0
            cpu_alloc_map = {}

            while changed and iteration < 20:

                changed = False
                iteration += 1

                # 内层：给定当前分配，解凸优化
                for sid, server in enumerate(self.servers):
                    assigned_tasks = [
                        t for t in arrived
                        if assignment.get(t.idx) == sid
                    ]

                    alloc = self.resource_allocator.optimize(
                        assigned_tasks,
                        server.capacity
                    )

                    for tid, val in alloc.items():
                        cpu_alloc_map[(sid, tid)] = val

                # 外层：Best Response
                for task in arrived:

                    best_server, best_cost = self.scheduler.best_response(
                        task,
                        self.servers,
                        cpu_alloc_map,
                        self.lyapunov.virtual_queues
                    )

                    cloud_cost = task.duration + self.cloud_delay

                    if best_server is None or cloud_cost < best_cost:
                        new_assign = "cloud"
                    else:
                        new_assign = best_server

                    if assignment.get(task.idx) != new_assign:
                        assignment[task.idx] = new_assign
                        changed = True

            # ============================
            # 最终执行分配
            # ============================

            for task in arrived:

                final_assign = assignment.get(task.idx)

                if final_assign == "cloud":
                    cloud_output.append(task_list[task.idx])
                else:
                    server = self.servers[final_assign]
                    server.allocate_task(task, time)

                    arr = list(task_list[task.idx])
                    arr.append(final_assign)
                    edge_output.append(arr)

                waiting.remove(task)

            time += 1

        return edge_output, cloud_output