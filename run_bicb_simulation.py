#!/usr/bin/env python3
"""
Скрипт для симуляции ставок BiCB для конкретного рекламодателя.
"""

import numpy as np
import pandas as pd
import argparse
import sys
import os
from pathlib import Path

# ПОЛНОЕ отключение буферизации - запись напрямую в файл
class Unbuffered:
    def __init__(self, stream):
        self.stream = stream
    def write(self, data):
        self.stream.write(data)
        self.stream.flush()
    def flush(self):
        self.stream.flush()
    def __getattr__(self, attr):
        return getattr(self.stream, attr)

sys.stdout = Unbuffered(sys.stdout)
sys.stderr = Unbuffered(sys.stderr)

# Добавляем путь к модулям проекта
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bidding_train_env.strategy.bicb_bidding_strategy import BiCBBiddingStrategy
from bidding_train_env.environment.offline_env import OfflineEnv
from bidding_train_env.dataloader.test_dataloader import TestDataLoader

DEFAULT_PERIOD = 0
DEFAULT_ADVERTISER_ID = 1


def simulate_bicb_bidding(advertiser_id, period, dry_run=False):
    """Симуляция BiCB стратегии."""
    
    print(f"=" * 70, flush=True)
    print(f"Симуляция BiCB для рекламодателя {advertiser_id}, период {period}", flush=True)
    if dry_run:
        print("РЕЖИМ: DRY-RUN (только первые 3 шага)", flush=True)
    print(f"=" * 70, flush=True)
    print(flush=True)
    
    # Загрузка данных
    data_file = f'./data/bidding_period_{period}.csv'
    print(f"[1/5] Загрузка данных из {data_file}...", flush=True)
    data_loader = TestDataLoader(file_path=data_file)
    env = OfflineEnv()
    print(f"[1/5] ✓ Данные загружены", flush=True)
    print(flush=True)
    
    # Поиск рекламодателя
    print(f"[2/5] Поиск рекламодателя {advertiser_id}...", flush=True)
    target_key = None
    for key in data_loader.keys:
        delivery_period_index, adv_id, budget, cpc_upper, cpc_lower, max_time_step_index = key
        if adv_id == advertiser_id:
            target_key = key
            break
    
    if target_key is None:
        raise ValueError(f"Рекламодатель {advertiser_id} не найден!")
    
    delivery_period_index, advertiser_id, budget, cpc_upper, cpc_lower, max_time_step_index = target_key
    
    print(f"[2/5] ✓ Найден: бюджет={budget}, CPC=[{cpc_lower}, {cpc_upper}]", flush=True)
    print(flush=True)
    
    # Инициализация агента
    print(f"[3/5] Инициализация BiCB агента...", flush=True)
    agent = BiCBBiddingStrategy(
        budget=budget,
        max_ts=max_time_step_index,
        advertiser_id=advertiser_id,
        cpc_upper=cpc_upper,
        cpc_lower=cpc_lower
    )
    print(f"[3/5] ✓ Агент инициализирован", flush=True)
    print(flush=True)
    
    # Получение данных
    print(f"[4/5] Подготовка данных симуляции...", flush=True)
    time_step_index_lst, p_values, least_winning_costs, pctrs = data_loader.mock_data(target_key)
    total_steps = len(time_step_index_lst)
    
    if dry_run:
        time_step_index_lst = time_step_index_lst[:3]  # Только первые 3 шага
        print(f"[4/5] ✓ DRY-RUN: будет обработано {len(time_step_index_lst)} шагов из {total_steps}", flush=True)
    else:
        print(f"[4/5] ✓ Всего шагов для обработки: {total_steps}", flush=True)
    print(flush=True)
    
    # Симуляция
    print(f"[5/5] Запуск симуляции...", flush=True)
    print(f"=" * 70, flush=True)
    print(flush=True)
    
    history = {
        "historyBids": [],
        "historyAuctionResult": [],
        "historyImpressionResult": [],
        "historyLeastWinningCost": [],
        "historyPValueInfo": []
    }
    
    results = []
    
    for idx, timeStep_index in enumerate(time_step_index_lst):
        print(f"Шаг {idx+1}/{len(time_step_index_lst)}: time_step={timeStep_index}, бюджет={agent.remaining_budget:.2f}", flush=True)
        
        p_value = p_values[timeStep_index]
        least_winning_cost = least_winning_costs[timeStep_index]
        pctr = pctrs[timeStep_index]
        
        if agent.remaining_budget < env.min_remaining_budget:
            bid = np.zeros(p_value.shape[0])
        else:
            # Подавляем вывод от bidding
            import io
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                bid = agent.bidding(
                    timeStep_index, p_value, history["historyPValueInfo"],
                    history["historyBids"], history["historyAuctionResult"],
                    history["historyImpressionResult"], history["historyLeastWinningCost"]
                )
        
        tick_value, tick_cost, tick_click, tick_status = env.simulate_ad_bidding(
            p_value, pctr, bid, least_winning_cost
        )
        
        # Обработка overcost
        import math
        over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)
        while over_cost_ratio > 0:
            pv_index = np.where(tick_status == 1)[0]
            N = math.ceil(len(pv_index) * over_cost_ratio)
            dropped_pv_index = pv_index[-N:]
            bid[dropped_pv_index] = 0
            tick_value, tick_cost, tick_click, tick_status = env.simulate_ad_bidding(
                p_value, pctr, bid, least_winning_cost
            )
            over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)
        
        step_cost = np.sum(tick_cost)
        step_clicks = np.sum(tick_click)
        step_reward = np.sum(tick_value)
        step_impressions = np.sum(tick_status)
        
        agent.remaining_budget -= step_cost
        
        print(f"  → траты={step_cost:.2f}, клики={int(step_clicks)}, показы={int(step_impressions)}", flush=True)
        
        results.append({
            'time_step': timeStep_index,
            'step_cost': step_cost,
            'clicks': step_clicks,
            'impressions': step_impressions,
            'reward': step_reward,
            'remaining_budget': agent.remaining_budget
        })
        
        # Обновление истории
        tem_history_p_value_info = [(p_value[i], 0.0) for i in range(p_value.shape[0])]
        history["historyPValueInfo"].append(np.array(tem_history_p_value_info))
        history["historyBids"].append(bid)
        history["historyLeastWinningCost"].append(least_winning_cost)
        tem_auction_result = np.array(
            [(tick_status[i], tick_click[i], tick_cost[i]) for i in range(tick_status.shape[0])]
        )
        history["historyAuctionResult"].append(tem_auction_result)
        tem_impression_result = np.array([(tick_value[i], tick_value[i]) for i in range(p_value.shape[0])])
        history["historyImpressionResult"].append(tem_impression_result)
    
    df_results = pd.DataFrame(results)
    df_results['cumulative_cost'] = df_results['step_cost'].cumsum()
    df_results['cumulative_clicks'] = df_results['clicks'].cumsum()
    
    total_cost = budget - agent.remaining_budget
    total_clicks = df_results['clicks'].sum()
    
    print(flush=True)
    print(f"=" * 70, flush=True)
    print(f"РЕЗУЛЬТАТЫ:", flush=True)
    print(f"  Бюджет: {budget:.2f}", flush=True)
    print(f"  Потрачено: {total_cost:.2f} ({total_cost/budget*100:.2f}%)", flush=True)
    print(f"  Кликов: {int(total_clicks)}", flush=True)
    print(f"  Показов: {int(df_results['impressions'].sum())}", flush=True)
    print(f"=" * 70, flush=True)
    
    return df_results, budget, cpc_upper, cpc_lower


def parse_arguments():
    parser = argparse.ArgumentParser(description='Симуляция BiCB стратегии')
    parser.add_argument('-a', '--advertiser', type=int, default=DEFAULT_ADVERTISER_ID)
    parser.add_argument('-p', '--period', type=int, default=DEFAULT_PERIOD)
    parser.add_argument('--dry-run', action='store_true', help='Режим тестирования (только 3 шага)')
    return parser.parse_args()


def main():
    args = parse_arguments()
    
    df_results, budget, cpc_upper, cpc_lower = simulate_bicb_bidding(
        args.advertiser, args.period, dry_run=args.dry_run
    )
    
    output_csv = f'bicb_advertiser_{args.advertiser}_period_{args.period}_results.csv'
    df_results.to_csv(output_csv, index=False)
    
    print(flush=True)
    print(f"✅ Результаты сохранены в: {output_csv}", flush=True)
    print(f"   Строк: {len(df_results)}", flush=True)
    print(flush=True)


if __name__ == '__main__':
    main()
