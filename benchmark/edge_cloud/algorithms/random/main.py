import numpy as np
def get_idx_list(task_list, dataset, delay):
    np.random.shuffle(task_list)
    split_index = np.random.randint(1, len(task_list))
    edge_task_list = task_list[:split_index]
    cloud_task_list = task_list[split_index:]
    return edge_task_list, cloud_task_list