# -*- coding: utf-8 -*-
import numpy as np

# 资源指标索引定义
cpu_idx = 0
io_idx = 1
bandwidth_idx = 2
ram_idx = 3
timestamp_idx = 4
duration_idx = 5
# 原框架资源维度
resource_n = 4


class Objective:
    def __init__(self,
                 running_time,
                 avg_completion_time,
                 avg_waiting_time,
                 load_variance,
                 resource_utilization,
                 edge_ratio,
                 cloud_ratio):

        # 核心指标（NSC计算所需）
        self.running_time = running_time  # T_makespan: 算法执行时间（makespan）
        self.avg_completion_time = avg_completion_time  # T̄_completion: 平均完成时间
        self.resource_utilization = resource_utilization  # U_resource: 资源利用率
        
        # 其他性能指标
        self.avg_waiting_time = avg_waiting_time
        self.load_variance = load_variance
        self.edge_ratio = edge_ratio
        self.cloud_ratio = cloud_ratio

        # 效率指标
        self.efficiency = -1
        self.reward = running_time + avg_completion_time

    def set_efficiency(self, efficiency):
        """设置算法效率（执行时间，单位：毫秒）"""
        self.efficiency = efficiency


def get_objective(edge_task_list,
                  cloud_task_list,
                  delay,
                  icm_metrics=None):
    """
    计算任务调度的性能指标
    
    参数:
    edge_task_list: 边缘服务器任务列表
    cloud_task_list: 云服务器任务列表  
    delay: 云边通信延迟
    icm_metrics: ICM算法额外指标（可选）
    
    返回:
    Objective对象，包含所有性能指标
    """

    # ================= EDGE SERVER COUNT =================
    if len(edge_task_list) > 0:
        server_ids = [int(task[-1]) for task in edge_task_list]
        server_m = max(server_ids) + 1
    else:
        server_m = 1

    server_time = np.zeros(server_m)
    server_busy_time = np.zeros(server_m)

    total_completion = 0
    total_waiting = 0

    # ================= EDGE SERVER SCHEDULING =================
    for task in edge_task_list:
        task = np.array(task)

        server_id = int(task[-1])
        duration = task[duration_idx]
        arrival = task[timestamp_idx]

        # 计算任务开始时间和完成时间
        start_time = max(server_time[server_id], arrival)
        finish_time = start_time + duration

        # 计算完成时间和等待时间
        completion_time = finish_time - arrival
        waiting_time = start_time - arrival

        total_completion += completion_time
        total_waiting += waiting_time

        # 更新服务器状态
        server_time[server_id] = finish_time
        server_busy_time[server_id] += duration

    # 边缘服务器的最大完成时间
    running_time_edge = np.max(server_time) if len(edge_task_list) > 0 else 0

    # ================= CLOUD SERVER SCHEDULING =================
    if cloud_task_list is None or len(cloud_task_list) == 0:
        cloud_count = 0
        cloud_completion = 0
        cloud_waiting = 0
        running_time_cloud = 0
    else:
        cloud_array = np.array(cloud_task_list)
        cloud_count = len(cloud_array)

        # 云任务完成时间 = 任务执行时间 + 云边通信延迟
        completion_times = cloud_array[:, duration_idx] + delay
        waiting_times = np.zeros(cloud_count)  # 云任务假设无等待时间

        cloud_completion = np.sum(completion_times)
        cloud_waiting = np.sum(waiting_times)

        # 云服务器的最大完成时间
        running_time_cloud = np.max(completion_times) if cloud_count > 0 else 0

    # ================= TOTAL METRICS =================
    total_task_num = len(edge_task_list) + cloud_count

    if total_task_num == 0:
        avg_completion_time = 0
        avg_waiting_time = 0
    else:
        # 总平均完成时间
        avg_completion_time = (total_completion + cloud_completion) / total_task_num
        # 总平均等待时间
        avg_waiting_time = (total_waiting + cloud_waiting) / total_task_num

    # 总makespan = max(边缘完成时间, 云完成时间)
    running_time = max(running_time_edge, running_time_cloud)

    # ================= LOAD BALANCE METRIC =================
    if len(edge_task_list) > 0:
        tasks_per_server = np.zeros(server_m)
        for task in edge_task_list:
            tasks_per_server[int(task[-1])] += 1
        load_variance = np.var(tasks_per_server)  # 服务器负载方差
    else:
        load_variance = 0

    # ================= RESOURCE UTILIZATION =================
    if running_time_edge > 0:
        # 每个边缘服务器的资源利用率 = 忙碌时间 / 总时间
        utilization_per_server = server_busy_time / running_time_edge
        # 平均资源利用率
        resource_utilization = np.mean(utilization_per_server)
    else:
        resource_utilization = 0

    # ================= EDGE / CLOUD RATIO =================
    if total_task_num > 0:
        edge_ratio = len(edge_task_list) / total_task_num  # 边缘任务比例
        cloud_ratio = cloud_count / total_task_num  # 云任务比例
    else:
        edge_ratio = 0
        cloud_ratio = 0

    # 返回包含所有指标的Objective对象
    return Objective(
        running_time=running_time,                    # T_makespan
        avg_completion_time=avg_completion_time,     # T̄_completion
        avg_waiting_time=avg_waiting_time,
        load_variance=load_variance,
        resource_utilization=resource_utilization,    # U_resource
        edge_ratio=edge_ratio,
        cloud_ratio=cloud_ratio
    )