import numpy as np


class Task:
    """任务类"""
    def __init__(self, idx, features):
        self.idx = idx
        self.cpu = features[0]
        self.io = features[1]
        self.bandwidth = features[2]
        self.ram = features[3]
        self.timestamp = features[4]
        self.duration = features[5]

        self.latitude = features[6] if len(features) > 6 else 0
        self.longitude = features[7] if len(features) > 7 else 0

        # 动态属性
        self.start_time = 0
        self.remaining_time = 0
        self.completion_time = 0

    def get_resource_vector(self):
        return np.array([self.cpu, self.io, self.bandwidth, self.ram])


class Server:
    """服务器类"""

    def __init__(self, capacity=[1.0, 1.0, 1.0, 1.0], position=None):
        self.capacity = np.array(capacity)
        self.position = position
        self.current_usage = np.zeros(4)
        self.running_tasks = []

    def get_utilization(self):
        return self.current_usage / self.capacity

    def can_allocate(self, task):
        return np.all(self.current_usage + task.get_resource_vector() <= self.capacity)

    def allocate_task(self, task, current_time):
        self.current_usage += task.get_resource_vector()
        task.remaining_time = task.duration
        task.start_time = current_time
        self.running_tasks.append(task)

    def update_running_tasks(self):
        completed = []

        for task in self.running_tasks:
            task.remaining_time -= 1
            if task.remaining_time <= 0:
                completed.append(task)

        for task in completed:
            self.current_usage -= task.get_resource_vector()
            self.running_tasks.remove(task)

        return completed