#!/usr/bin/env python3
"""
Скрипт для сравнения кумулятивных трат: оригинальный датасет vs BiCB алгоритм.

Использование:
    python compare_bicb_vs_original.py --advertiser 1 --period 0
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path

# Настройки по умолчанию
DEFAULT_PERIOD = 0
DEFAULT_ADVERTISER_ID = 1


def load_original_data(advertiser_id, period):
    """Загрузка и расчет кумулятивных трат из оригинального датасета."""
    data_file = f'data/bidding_period_{period}.csv'
    
    print(f"Загрузка оригинальных данных из {data_file}...")
    df = pd.read_csv(data_file)
    
    # Фильтрация по рекламодателю
    advertiser_data = df[df['advertiser_id'] == advertiser_id].copy()
    
    if len(advertiser_data) == 0:
        raise ValueError(f"Нет данных для рекламодателя {advertiser_id}")
    
    print(f"Оригинальных записей: {len(advertiser_data)}")
    
    # Получение параметров
    budget = advertiser_data['budget'].iloc[0]
    cpc_upper = advertiser_data['cpc_upper'].iloc[0]
    cpc_lower = advertiser_data['cpc_lower'].iloc[0]
    
    # Группировка по time_step_index
    cost_by_timestep = advertiser_data.groupby('time_step_index').agg({
        'cost': 'sum',
        'is_click': 'sum',
        'pv_index': 'count',
        'p_value': lambda x: (x * advertiser_data.loc[x.index, 'pctr']).sum()  # reward = p_value * pctr для выигранных
    }).reset_index()
    
    # Правильный расчет reward: для каждой строки умножаем p_value на is_click (фактический клик)
    advertiser_data['actual_reward'] = advertiser_data['p_value'] * advertiser_data['is_click']
    cost_by_timestep = advertiser_data.groupby('time_step_index').agg({
        'cost': 'sum',
        'is_click': 'sum',
        'pv_index': 'count',
        'actual_reward': 'sum'
    }).reset_index()
    
    cost_by_timestep.columns = ['time_step', 'step_cost', 'clicks', 'impressions', 'step_reward']
    cost_by_timestep['cumulative_cost'] = cost_by_timestep['step_cost'].cumsum()
    cost_by_timestep['cumulative_clicks'] = cost_by_timestep['clicks'].cumsum()
    cost_by_timestep['cumulative_reward'] = cost_by_timestep['step_reward'].cumsum()
    
    total_cost = cost_by_timestep['cumulative_cost'].iloc[-1]
    total_clicks = cost_by_timestep['cumulative_clicks'].iloc[-1]
    total_reward = cost_by_timestep['cumulative_reward'].iloc[-1]
    
    print(f"Оригинал - Бюджет: {budget:.2f}, Потрачено: {total_cost:.2f} ({total_cost/budget*100:.2f}%)")
    print(f"Оригинал - Кликов: {int(total_clicks)}, Показов: {int(cost_by_timestep['impressions'].sum())}")
    print(f"Оригинал - Конверсионный Value: {total_reward:.2f}")
    
    return cost_by_timestep, budget, cpc_upper, cpc_lower


def load_bicb_data(advertiser_id, period):
    """Загрузка результатов BiCB симуляции."""
    bicb_file = f'bicb_advertiser_{advertiser_id}_period_{period}_results.csv'
    
    if not Path(bicb_file).exists():
        raise FileNotFoundError(f"Файл {bicb_file} не найден! Запустите сначала симуляцию BiCB.")
    
    print(f"\nЗагрузка результатов BiCB из {bicb_file}...")
    df_bicb = pd.read_csv(bicb_file)
    
    # Добавляем кумулятивный reward если его нет
    if 'cumulative_reward' not in df_bicb.columns:
        df_bicb['cumulative_reward'] = df_bicb['reward'].cumsum()
    
    total_cost = df_bicb['cumulative_cost'].iloc[-1]
    total_clicks = df_bicb['cumulative_clicks'].iloc[-1]
    total_reward = df_bicb['cumulative_reward'].iloc[-1]
    
    print(f"BiCB - Потрачено: {total_cost:.2f}")
    print(f"BiCB - Кликов: {int(total_clicks)}, Показов: {int(df_bicb['impressions'].sum())}")
    print(f"BiCB - Конверсионный Value: {total_reward:.2f}")
    
    return df_bicb


def plot_comparison(original_data, bicb_data, advertiser_id, period, budget, cpc_upper, cpc_lower):
    """
    Построение сравнительных графиков.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14))
    
    # График 1: Кумулятивные траты - сравнение
    ax1.plot(original_data['time_step'], original_data['cumulative_cost'], 
             linewidth=2.5, color='#2E86AB', marker='o', markersize=3, alpha=0.8, 
             label='Оригинал')
    ax1.plot(bicb_data['time_step'], bicb_data['cumulative_cost'], 
             linewidth=2.5, color='#E63946', marker='s', markersize=3, alpha=0.8, 
             label='BiCB')
    
    # Линия бюджета
    ax1.axhline(y=budget, color='black', linestyle='--', 
                linewidth=2, label=f'Бюджет: {budget:.2f}', alpha=0.7)
    
    # Финальные суммы
    original_final = original_data['cumulative_cost'].iloc[-1]
    bicb_final = bicb_data['cumulative_cost'].iloc[-1]
    
    ax1.axhline(y=original_final, color='#2E86AB', linestyle=':', 
                linewidth=1.5, alpha=0.5)
    ax1.axhline(y=bicb_final, color='#E63946', linestyle=':', 
                linewidth=1.5, alpha=0.5)
    
    ax1.set_xlabel('Временной шаг (time_step_index)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Кумулятивные траты', fontsize=12, fontweight='bold')
    
    improvement = ((original_final - bicb_final) / original_final * 100) if original_final > bicb_final else 0
    title = f'Сравнение кумулятивных трат: Оригинал vs BiCB\n'
    title += f'Рекламодатель {advertiser_id}, Период {period} | '
    title += f'Оригинал: {original_final:.2f} vs BiCB: {bicb_final:.2f}'
    if improvement > 0:
        title += f' | Экономия: {improvement:.1f}%'
    
    ax1.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=11, loc='upper left')
    
    # График 2: Кумулятивный конверсионный Value (reward)
    ax2.plot(original_data['time_step'], original_data['cumulative_reward'], 
             linewidth=2.5, color='#2E86AB', marker='o', markersize=3, alpha=0.8, 
             label='Оригинал')
    ax2.plot(bicb_data['time_step'], bicb_data['cumulative_reward'], 
             linewidth=2.5, color='#E63946', marker='s', markersize=3, alpha=0.8, 
             label='BiCB')
    
    original_reward_final = original_data['cumulative_reward'].iloc[-1]
    bicb_reward_final = bicb_data['cumulative_reward'].iloc[-1]
    
    ax2.axhline(y=original_reward_final, color='#2E86AB', linestyle=':', 
                linewidth=1.5, alpha=0.5)
    ax2.axhline(y=bicb_reward_final, color='#E63946', linestyle=':', 
                linewidth=1.5, alpha=0.5)
    
    ax2.set_xlabel('Временной шаг (time_step_index)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Кумулятивный конверсионный Value', fontsize=12, fontweight='bold')
    
    reward_diff = bicb_reward_final - original_reward_final
    reward_pct = (reward_diff / original_reward_final * 100) if original_reward_final > 0 else 0
    
    title = f'Сравнение кумулятивного конверсионного Value\n'
    title += f'Оригинал: {original_reward_final:.2f} vs BiCB: {bicb_reward_final:.2f}'
    if reward_diff != 0:
        title += f' | Разница: {reward_diff:+.2f} ({reward_pct:+.1f}%)'
    
    ax2.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(fontsize=11, loc='upper left')
    
    # График 3: Кумулятивные клики
    ax3.plot(original_data['time_step'], original_data['cumulative_clicks'], 
             linewidth=2.5, color='#2E86AB', marker='o', markersize=3, alpha=0.8, 
             label='Оригинал')
    ax3.plot(bicb_data['time_step'], bicb_data['cumulative_clicks'], 
             linewidth=2.5, color='#E63946', marker='s', markersize=3, alpha=0.8, 
             label='BiCB')
    
    ax3.set_xlabel('Временной шаг (time_step_index)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Кумулятивные клики', fontsize=12, fontweight='bold')
    
    original_clicks = original_data['cumulative_clicks'].iloc[-1]
    bicb_clicks = bicb_data['cumulative_clicks'].iloc[-1]
    clicks_diff = bicb_clicks - original_clicks
    clicks_pct = (clicks_diff / original_clicks * 100) if original_clicks > 0 else 0
    
    title = f'Сравнение кумулятивных кликов\n'
    title += f'Оригинал: {int(original_clicks)} vs BiCB: {int(bicb_clicks)}'
    if clicks_diff != 0:
        title += f' | Разница: {clicks_diff:+.0f} ({clicks_pct:+.1f}%)'
    
    ax3.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.legend(fontsize=11, loc='upper left')
    
    plt.tight_layout()
    
    # Сохранение графика
    output_file = f'comparison_advertiser_{advertiser_id}_period_{period}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nГрафик сохранен в файл: {output_file}")
    
    plt.show()


def print_summary(original_data, bicb_data, budget, cpc_upper, cpc_lower):
    """Вывод сводной статистики."""
    original_cost = original_data['cumulative_cost'].iloc[-1]
    bicb_cost = bicb_data['cumulative_cost'].iloc[-1]
    original_clicks = original_data['cumulative_clicks'].iloc[-1]
    bicb_clicks = bicb_data['cumulative_clicks'].iloc[-1]
    original_reward = original_data['cumulative_reward'].iloc[-1]
    bicb_reward = bicb_data['cumulative_reward'].iloc[-1]
    
    original_cpc = original_cost / original_clicks if original_clicks > 0 else 0
    bicb_cpc = bicb_cost / bicb_clicks if bicb_clicks > 0 else 0
    original_roi = original_reward / original_cost if original_cost > 0 else 0
    bicb_roi = bicb_reward / bicb_cost if bicb_cost > 0 else 0
    
    print(f"\n{'='*70}")
    print(f"СВОДНАЯ СТАТИСТИКА:")
    print(f"{'='*70}")
    print(f"Бюджет: {budget:.2f}")
    print(f"CPC границы: [{cpc_lower:.4f}, {cpc_upper:.4f}]")
    print(f"")
    print(f"{'Метрика':<30} {'Оригинал':>15} {'BiCB':>15} {'Разница':>15}")
    print(f"{'-'*70}")
    print(f"{'Всего потрачено':<30} {original_cost:>15.2f} {bicb_cost:>15.2f} {bicb_cost-original_cost:>+15.2f}")
    print(f"{'Использовано бюджета (%)':<30} {original_cost/budget*100:>15.2f} {bicb_cost/budget*100:>15.2f} {(bicb_cost-original_cost)/budget*100:>+15.2f}")
    print(f"{'Кликов':<30} {original_clicks:>15.0f} {bicb_clicks:>15.0f} {bicb_clicks-original_clicks:>+15.0f}")
    print(f"{'Средний CPC':<30} {original_cpc:>15.4f} {bicb_cpc:>15.4f} {bicb_cpc-original_cpc:>+15.4f}")
    print(f"{'Конверсионный Value':<30} {original_reward:>15.2f} {bicb_reward:>15.2f} {bicb_reward-original_reward:>+15.2f}")
    print(f"{'ROI (Value/Cost)':<30} {original_roi:>15.4f} {bicb_roi:>15.4f} {bicb_roi-original_roi:>+15.4f}")
    
    if original_cost > bicb_cost:
        savings = original_cost - bicb_cost
        savings_pct = (savings / original_cost) * 100
        print(f"\n💰 BiCB сэкономил: {savings:.2f} ({savings_pct:.2f}%)")
    elif bicb_cost > original_cost:
        overspend = bicb_cost - original_cost
        overspend_pct = (overspend / original_cost) * 100
        print(f"\n⚠️  BiCB потратил больше: +{overspend:.2f} (+{overspend_pct:.2f}%)")
    else:
        print(f"\n➡️  Траты идентичны")
    
    print(f"{'='*70}\n")


def parse_arguments():
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description='Сравнение оригинальных трат и BiCB',
        epilog='''
Примеры использования:
  python compare_bicb_vs_original.py --advertiser 1 --period 0
  python compare_bicb_vs_original.py -a 1 -p 0
        '''
    )
    
    parser.add_argument('-a', '--advertiser', type=int, default=DEFAULT_ADVERTISER_ID,
                        help=f'ID рекламодателя (по умолчанию: {DEFAULT_ADVERTISER_ID})')
    parser.add_argument('-p', '--period', type=int, default=DEFAULT_PERIOD,
                        help=f'Номер периода (0-5) (по умолчанию: {DEFAULT_PERIOD})')
    
    return parser.parse_args()


def main():
    """Основная функция."""
    args = parse_arguments()
    
    print(f"\n{'='*70}")
    print(f"Сравнение: Оригинальный датасет vs BiCB алгоритм")
    print(f"Рекламодатель {args.advertiser}, Период {args.period}")
    print(f"{'='*70}\n")
    
    # Загрузка данных
    original_data, budget, cpc_upper, cpc_lower = load_original_data(args.advertiser, args.period)
    bicb_data = load_bicb_data(args.advertiser, args.period)
    
    # Вывод статистики
    print_summary(original_data, bicb_data, budget, cpc_upper, cpc_lower)
    
    # Построение графиков
    plot_comparison(original_data, bicb_data, args.advertiser, args.period, 
                   budget, cpc_upper, cpc_lower)
    
    # Сохранение сравнительных данных
    merged = pd.merge(
        original_data[['time_step', 'cumulative_cost', 'cumulative_clicks', 'cumulative_reward']], 
        bicb_data[['time_step', 'cumulative_cost', 'cumulative_clicks', 'cumulative_reward']], 
        on='time_step', 
        suffixes=('_original', '_bicb')
    )
    merged['cost_difference'] = merged['cumulative_cost_original'] - merged['cumulative_cost_bicb']
    merged['clicks_difference'] = merged['cumulative_clicks_bicb'] - merged['cumulative_clicks_original']
    merged['reward_difference'] = merged['cumulative_reward_bicb'] - merged['cumulative_reward_original']
    
    output_csv = f'comparison_advertiser_{args.advertiser}_period_{args.period}.csv'
    merged.to_csv(output_csv, index=False)
    print(f"Сравнительные данные сохранены в: {output_csv}\n")


if __name__ == '__main__':
    main()

