# moss/lyapunov_optimizer.py
import numpy as np

class LyapunovOptimizer:
    """Lyapunov优化器"""
    def __init__(self, V=1.0, target_utilization=0.8):
        self.V = V  # 控制参数
        self.target_utilization = target_utilization
        self.virtual_queues = np.zeros(4)  # 4种资源
        
    def update_queues(self, resource_usage):
        """更新虚拟队列"""
        # resource_usage: 当前时隙的资源使用率
        deviation = resource_usage - self.target_utilization
        self.virtual_queues = np.maximum(self.virtual_queues + deviation, 0)
        
    def compute_penalty(self, task_duration, resource_vector):
        """计算惩罚项（漂移加惩罚）"""
        # 原始目标：最小化完成时间
        base_cost = task_duration
        
        # 虚拟队列惩罚项
        queue_penalty = np.dot(self.virtual_queues, resource_vector)
        
        # 总成本 = 基础成本 + (1/V)*队列惩罚
        total_cost = base_cost + (1/self.V) * queue_penalty
        
        return total_cost