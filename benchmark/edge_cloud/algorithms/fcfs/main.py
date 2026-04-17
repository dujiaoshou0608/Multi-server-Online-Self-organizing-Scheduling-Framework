import numpy as np

def get_idx_list(task_list, dataset, delay):
    # global nearest_index
    # resource_n = 4
    # edge_server_resource_remain = np.array([1, 1, 1, 1], dtype=float)
    # zeros_column = np.zeros((task_list.shape[0], 1))
    # task_scheduling = np.hstack((task_list, zeros_column))
    # task_scheduling[:, 4] = 0
    # edge_task_index = []
    # cloud_task_index = []
    # edge_task_list = np.empty((0, task_list.shape[1]))
    # cloud_task_list = np.empty((0, task_list.shape[1]))
    # task_undo = np.array(list(range(len(task_list))))
    #
    # # delay = 10
    # now = 0
    #
    # while task_undo.size != 0:
    #     # 如果资源条件满足
    #     index = task_undo[0]
    #     task_resource_require = np.array(task_list[index, :resource_n])
    #     if np.all(np.greater(edge_server_resource_remain, task_resource_require)):
    #         # 更新剩余资源
    #         edge_server_resource_remain -= task_resource_require
    #         # 加到edge_task_list
    #         edge_task_index.append(index)
    #         edge_task_list = np.append(edge_task_list, [task_list[index]], axis=0)
    #         task_undo = task_undo[1:]
    #         # 更新 finish time
    #         task_scheduling[index, 6] = now + task_scheduling[index, 5]
    #     # 如果资源条件不满足
    #     else:
    #         # 找到nearest finish time
    #         nearest_finish_time = math.inf
    #         for i in edge_task_index:
    #             if task_scheduling[i, 6] < nearest_finish_time:
    #                 nearest_finish_time = task_scheduling[i, 6]
    #                 nearest_index = i
    #         # 更新到达时间
    #         task_scheduling[index, 4] = nearest_finish_time
    #         # 如果等做完再做的时间小于到云做完返回的时间
    #         if task_scheduling[index, 4] + task_scheduling[index, 5] < now + delay + task_scheduling[index, 5]:
    #             # 卸载nearest finish time的任务
    #             task_scheduling[nearest_index, 6] = math.inf
    #             # 更新资源
    #             now = nearest_finish_time
    #             return_resource = np.array(task_list[nearest_index, :resource_n])
    #             edge_server_resource_remain += return_resource
    #         # 否则去云服务器
    #         else:
    #             # 加到cloud_task_list
    #             cloud_task_index.append(index)
    #             cloud_task_list = np.append(cloud_task_list, [task_list[index]], axis=0)
    #             task_undo = task_undo[1:]
    edge_task_list = []
    cloud_task_list = []

    for task in task_list:
        task_with_server = list(task) + [0]  # 永远 server 0
        edge_task_list.append(task_with_server)

    return edge_task_list, cloud_task_list
