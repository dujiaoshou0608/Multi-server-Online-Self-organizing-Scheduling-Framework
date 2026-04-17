# -*- coding: utf-8 -*-
import importlib
import sys
import time
import numpy as np
import json
from collections import defaultdict

from algorithms.objective import get_objective
from data import DataGenerator


def check_modules_in_file(file_path):
    algorithm_list = []
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith('#') or line.strip() == '':
                continue
            module_name = '.' + line.strip() + '.main'
            algorithm = importlib.import_module(module_name, package='algorithms')
            algorithm_list.append(algorithm)
    return algorithm_list


def ensure_2d_array(task_list):
    """
    强制保证 task_list 为 2D numpy array
    防止 EOH / PSO 等算法因维度问题崩溃
    """
    task_array = np.array(task_list)

    if task_array.ndim == 1:
        task_array = task_array.reshape(1, -1)

    return task_array


def start_exp(task_list, algorithm, dataset, delay):

    # ===== 每个算法独立 copy，防止内部修改污染 =====
    task_list_safe = ensure_2d_array(task_list.copy())

    start_time = int(time.time() * 1000)

    result = algorithm.get_idx_list(task_list_safe, dataset, delay)

    if len(result) == 3:
        edge_task_list, cloud_task_list, icm_metrics = result
    else:
        edge_task_list, cloud_task_list = result
        icm_metrics = None

    end_time = int(time.time() * 1000)

    objective = get_objective(
        edge_task_list,
        cloud_task_list,
        delay,
        icm_metrics
    )

    objective.set_efficiency(end_time - start_time)

    return objective


if __name__ == '__main__':

    algorithms_file_path = './algs'
    algorithm_list = check_modules_in_file(algorithms_file_path)

    task_n = int(sys.argv[1])
    server_m = int(sys.argv[2])
    delay = int(sys.argv[3])
    dataset = sys.argv[4]
    
    # 新增：设置运行次数
    num_runs = 50
    print(f"\n========== Running {num_runs} experiments on {dataset.upper()} dataset ==========\n")

    data_generator = DataGenerator(dataset)
    
    # 生成50组不同的任务数据
    all_task_lists = []
    for run_idx in range(num_runs):
        raw_task_list = data_generator.get_instance(task_n, server_m)
        task_list = ensure_2d_array(raw_task_list)
        all_task_lists.append(task_list)

    print("\n========== Edge-Cloud Scheduling Results (50 runs per algorithm) ==========\n")

    # 用于存储所有算法的详细结果
    results_summary = {}
    # 用于存储每个算法的三个核心指标极值
    algorithm_extremes = {}

    for algorithm in algorithm_list:
        algorithm_name = algorithm.__name__
        results_summary[algorithm_name] = {
            'running_time': [],
            'avg_completion_time': [],
            'avg_waiting_time': [],
            'load_variance': [],
            'resource_utilization': [],
            'edge_ratio': [],
            'cloud_ratio': [],
            'efficiency': []
        }
        
        # 为当前算法初始化极值字典
        algorithm_extremes[algorithm_name] = {
            'makespan': {'min': float('inf'), 'max': float('-inf')},
            'completion_time': {'min': float('inf'), 'max': float('-inf')},
            'resource_utilization': {'min': float('inf'), 'max': float('-inf')}
        }

        print(f"\nRunning {num_runs} experiments for algorithm: {algorithm_name}")
        
        for run_idx in range(num_runs):
            try:
                task_list = all_task_lists[run_idx].copy()
                objective = start_exp(task_list, algorithm, dataset, delay)
                
                # 收集结果
                results_summary[algorithm_name]['running_time'].append(objective.running_time)
                results_summary[algorithm_name]['avg_completion_time'].append(objective.avg_completion_time)
                results_summary[algorithm_name]['avg_waiting_time'].append(objective.avg_waiting_time)
                results_summary[algorithm_name]['load_variance'].append(objective.load_variance)
                results_summary[algorithm_name]['resource_utilization'].append(objective.resource_utilization)
                results_summary[algorithm_name]['edge_ratio'].append(objective.edge_ratio)
                results_summary[algorithm_name]['cloud_ratio'].append(objective.cloud_ratio)
                results_summary[algorithm_name]['efficiency'].append(objective.efficiency)
                
                # 更新当前算法的极值
                algo_extremes = algorithm_extremes[algorithm_name]
                algo_extremes['makespan']['min'] = min(algo_extremes['makespan']['min'], objective.running_time)
                algo_extremes['makespan']['max'] = max(algo_extremes['makespan']['max'], objective.running_time)
                algo_extremes['completion_time']['min'] = min(algo_extremes['completion_time']['min'], objective.avg_completion_time)
                algo_extremes['completion_time']['max'] = max(algo_extremes['completion_time']['max'], objective.avg_completion_time)
                algo_extremes['resource_utilization']['min'] = min(algo_extremes['resource_utilization']['min'], objective.resource_utilization)
                algo_extremes['resource_utilization']['max'] = max(algo_extremes['resource_utilization']['max'], objective.resource_utilization)
                
                if run_idx % 10 == 0 and run_idx > 0:
                    print(f"  Completed {run_idx}/{num_runs} runs...")
                    
            except Exception as e:
                print(f"  ❌ Error in run {run_idx+1}: {e}")

        # 计算统计量
        metrics = results_summary[algorithm_name]
        avg_running_time = np.mean(metrics['running_time'])
        std_running_time = np.std(metrics['running_time'])
        avg_avg_completion_time = np.mean(metrics['avg_completion_time'])
        avg_avg_waiting_time = np.mean(metrics['avg_waiting_time'])
        avg_load_variance = np.mean(metrics['load_variance'])
        avg_resource_utilization = np.mean(metrics['resource_utilization'])
        avg_edge_ratio = np.mean(metrics['edge_ratio'])
        avg_cloud_ratio = np.mean(metrics['cloud_ratio'])
        avg_efficiency = np.mean(metrics['efficiency'])

        print(f"\nAlgorithm: {algorithm_name} (Averaged over {num_runs} runs)")
        print(f"  avg_makespan            : {avg_running_time:.4f} ± {std_running_time:.4f}")
        print(f"  avg_completion_time     : {avg_avg_completion_time:.4f}")
        print(f"  avg_waiting_time        : {avg_avg_waiting_time:.4f}")
        print(f"  load_variance           : {avg_load_variance:.4f}")
        print(f"  resource_utilization    : {avg_resource_utilization:.4f}")
        print(f"  edge_ratio              : {avg_edge_ratio:.4f}")
        print(f"  cloud_ratio             : {avg_cloud_ratio:.4f}")
        print(f"  avg_efficiency          : {avg_efficiency:.2f} ms")
        
        # 输出当前算法的极值
        algo_extremes = algorithm_extremes[algorithm_name]
        print(f"\n  === {algorithm_name} Core Metrics Extremes (50 runs) ===")
        print(f"  T_makespan: min={algo_extremes['makespan']['min']:.4f}, max={algo_extremes['makespan']['max']:.4f}")
        print(f"  T̄_completion: min={algo_extremes['completion_time']['min']:.4f}, max={algo_extremes['completion_time']['max']:.4f}")
        print(f"  U_resource: min={algo_extremes['resource_utilization']['min']:.4f}, max={algo_extremes['resource_utilization']['max']:.4f}")
        print("  --------------------------------------------------\n")

    # 保存每个算法的极值到单独的文件
    extremes_filename = f'{dataset}_algorithm_extremes.json'
    with open(extremes_filename, 'w') as f:
        json.dump(algorithm_extremes, f, indent=2)
    print(f"\nAlgorithm-specific extremes saved to '{extremes_filename}'")

    # 保存详细结果
    results_filename = f'{dataset}_results.json'
    with open(results_filename, 'w') as f:
        json.dump({
            'dataset': dataset,
            'task_n': task_n,
            'server_m': server_m,
            'delay': delay,
            'num_runs': num_runs,
            'algorithm_results': results_summary,
            'algorithm_extremes': algorithm_extremes
        }, f, indent=2)
    print(f"Detailed results saved to '{results_filename}'")

    # 生成汇总报告
    print("\n========== FINAL COMPARISON SUMMARY ==========\n")
    for algo_name, metrics in results_summary.items():
        avg_running_time = np.mean(metrics['running_time'])
        avg_efficiency = np.mean(metrics['efficiency'])
        print(f"{algo_name}:")
        print(f"  Average makespan: {avg_running_time:.4f}")
        print(f"  Average efficiency: {avg_efficiency:.2f} ms")
        print()

    print("All experiments completed successfully!\n")
    print(f"To calculate NSC later, you'll need to:")
    print(f"1. Run this script for all datasets (google, alibaba, eua)")
    print(f"2. Collect the algorithm_extremes files from each dataset")
    print(f"3. For each algorithm, use its extremes from all datasets to compute NSC")