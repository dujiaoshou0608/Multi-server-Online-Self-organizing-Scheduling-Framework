import math
import numpy as np

resource_n = 4

def get_valid_tasks(task_list, task_undo, edge_server_resource_remain):
    valid_tasks_index = np.empty((0, 2), int)
    for task_index in task_undo:
        resource_require = np.array(task_list[task_index, :resource_n])
        if np.all(np.greater(edge_server_resource_remain, resource_require)):
            valid_tasks_index = np.append(valid_tasks_index, [[task_index, 0]], axis=0)
    return valid_tasks_index

def get_idx_list(task_list, dataset, delay):
    # 边缘服务器剩余资源（单服务器，容量为1）
    edge_server_resource_remain = np.array([1, 1, 1, 1], dtype=float)
    
    # 为任务添加一列用于记录完成时间（索引6）
    zeros_column = np.zeros((task_list.shape[0], 1))
    task_scheduling = np.hstack((task_list, zeros_column))
    task_scheduling[:, 4] = 0  # 重置到达时间（假设所有任务开始时都可用）
    
    edge_task_list = np.empty((0, task_list.shape[1]))   # 原始特征，不含服务器ID
    cloud_task_list = np.empty((0, task_list.shape[1]))
    task_undo = list(range(len(task_list)))               # 未处理的任务索引
    
    now = 0
    while task_undo:
        valid_tasks_index = get_valid_tasks(task_list, task_undo, edge_server_resource_remain)
        
        if valid_tasks_index.size != 0:
            # 有可执行的任务
            valid_task_indices = valid_tasks_index[:, 0].astype(int)
            valid_tasks = task_list[valid_task_indices]
            # 计算响应比 (等待时间 + 执行时间) / 执行时间
            valid_tasks_index[:, 1] = (valid_tasks[:, 4] + valid_tasks[:, 5]) / valid_tasks[:, 5]
            # 按响应比降序排序（响应比越高越优先）
            sorted_indices = np.argsort(valid_tasks_index[:, 1])[::-1]
            sorted_valid_tasks_index = valid_tasks_index[sorted_indices]
            task_todo_index = int(sorted_valid_tasks_index[0, 0])
            
            # 分配资源
            task_resource_require = np.array(task_list[task_todo_index, :resource_n])
            edge_server_resource_remain -= task_resource_require
            edge_task_list = np.append(edge_task_list, [task_list[task_todo_index]], axis=0)
            task_undo.remove(task_todo_index)
            # 记录完成时间
            task_scheduling[task_todo_index, 6] = now + task_scheduling[task_todo_index, 5]
        else:
            # 当前无任务可执行，找到最早完成的边缘任务
            nearest_finish_time = math.inf
            nearest_index = None
            # 需要遍历已分配的任务（edge_task_list中记录了索引，但我们需要从task_scheduling获取时间）
            # 更简单：遍历所有在edge_task_list中的任务，查找其完成时间
            # 但我们没有直接保存任务索引列表，可以用另一个列表记录已调度到边缘的任务索引
            # 这里简化：直接遍历task_undo的反面（即已调度任务），但效率较低。
            # 建议维护一个已调度任务索引列表，这里临时实现：
            scheduled_indices = [i for i in range(len(task_list)) if i not in task_undo]
            for i in scheduled_indices:
                ft = task_scheduling[i, 6]
                if ft < nearest_finish_time:
                    nearest_finish_time = ft
                    nearest_index = i
            
            if nearest_index is None:
                # 理论上不会发生，但以防万一
                break
            
            # 将当前时间推进到最早完成时间
            now = nearest_finish_time
            
            # 释放该任务占用的资源
            return_resource = np.array(task_list[nearest_index, :resource_n])
            edge_server_resource_remain += return_resource
            # 将该任务的完成时间设为无穷大（表示已释放）
            task_scheduling[nearest_index, 6] = math.inf
            
            # 可选：检查是否有任务等待时间过长，卸载到云端
            # 由于HRRN是纯边缘算法，这里可以简单地将无法立即执行的任务留在原地，但为了兼容框架，
            # 我们可能需要在资源不足时直接将部分任务卸载到云，但HRRN本身不处理云。
            # 为了简化，我们暂时不做云卸载，所有任务最终都会在边缘执行（但这样可能会导致无限循环？）
            # 实际上，当没有可执行任务时，我们释放了一个已完成任务，重新循环即可。
    
    # ========== 修正点：为边缘任务添加服务器ID列 ==========
    if edge_task_list.shape[0] > 0:
        # 假设所有边缘任务都分配给服务器0（单服务器场景）
        server_ids = np.zeros((edge_task_list.shape[0], 1))
        edge_task_list = np.hstack((edge_task_list, server_ids))
    
    # cloud_task_list 保持原样（不添加服务器ID）
    return edge_task_list, cloud_task_list