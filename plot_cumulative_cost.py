#!/usr/bin/env python3
"""
Скрипт для построения графика кумулятивных (префиксных) трат рекламодателя в течение дня.

Использование:
    python plot_cumulative_cost.py --advertiser 0 --period 0
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path

# Настройки по умолчанию
DEFAULT_PERIOD = 0
DEFAULT_ADVERTISER_ID = 0

def load_data(file_path):
    """Загрузка данных из CSV файла."""
    print(f"Загрузка данных из {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Загружено {len(df)} записей")
    print(f"Уникальных рекламодателей: {df['advertiser_id'].nunique()}")
    print(f"Диапазон времени: {df['time_step_index'].min()} - {df['time_step_index'].max()}")
    return df

def calculate_cumulative_cost(df, advertiser_id):
    """
    Рассчитать кумулятивные траты для заданного рекламодателя.
    
    Args:
        df: DataFrame с данными
        advertiser_id: ID рекламодателя
    
    Returns:
        DataFrame с временем и кумулятивными тратами
    """
    # Фильтрация данных по рекламодателю
    advertiser_data = df[df['advertiser_id'] == advertiser_id].copy()
    
    if len(advertiser_data) == 0:
        raise ValueError(f"Нет данных для рекламодателя {advertiser_id}")
    
    print(f"\nДанных для рекламодателя {advertiser_id}: {len(advertiser_data)} записей")
    
    # Группировка по time_step_index и суммирование затрат
    cost_by_timestep = advertiser_data.groupby('time_step_index').agg({
        'cost': 'sum',
        'is_click': 'sum',
        'pv_index': 'count'  # количество показов
    }).reset_index()
    
    cost_by_timestep.columns = ['time_step', 'step_cost', 'clicks', 'impressions']
    
    # Расчет кумулятивной суммы
    cost_by_timestep['cumulative_cost'] = cost_by_timestep['step_cost'].cumsum()
    cost_by_timestep['cumulative_clicks'] = cost_by_timestep['clicks'].cumsum()
    
    # Бюджет рекламодателя
    budget = advertiser_data['budget'].iloc[0]
    
    print(f"\nСтатистика:")
    print(f"Бюджет: {budget:.2f}")
    print(f"Всего потрачено: {cost_by_timestep['cumulative_cost'].iloc[-1]:.2f}")
    print(f"Использовано бюджета: {cost_by_timestep['cumulative_cost'].iloc[-1] / budget * 100:.2f}%")
    print(f"Всего кликов: {int(cost_by_timestep['cumulative_clicks'].iloc[-1])}")
    print(f"Всего показов: {int(cost_by_timestep['impressions'].sum())}")
    print(f"Средняя цена клика: {cost_by_timestep['cumulative_cost'].iloc[-1] / max(cost_by_timestep['cumulative_clicks'].iloc[-1], 1):.4f}")
    
    return cost_by_timestep, budget

def plot_cumulative_cost(cost_data, advertiser_id, period, budget):
    """
    Построение графика кумулятивных трат.
    
    Args:
        cost_data: DataFrame с данными о тратах
        advertiser_id: ID рекламодателя
        period: номер периода
        budget: бюджет рекламодателя
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
    
    # График 1: Кумулятивные траты
    ax1.plot(cost_data['time_step'], cost_data['cumulative_cost'], 
             linewidth=2.5, color='#2E86AB', marker='o', markersize=3, alpha=0.8, label='Кумулятивные траты')
    ax1.fill_between(cost_data['time_step'], cost_data['cumulative_cost'], 
                      alpha=0.2, color='#2E86AB')
    
    # Линия бюджета
    ax1.axhline(y=budget, color='red', linestyle='--', 
                linewidth=2, label=f'Бюджет: {budget:.2f}', alpha=0.8)
    
    # Финальная сумма
    final_cost = cost_data['cumulative_cost'].iloc[-1]
    ax1.axhline(y=final_cost, color='green', linestyle=':', 
                linewidth=2, label=f'Итого потрачено: {final_cost:.2f}', alpha=0.8)
    
    ax1.set_xlabel('Временной шаг (time_step_index)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Кумулятивные траты', fontsize=12, fontweight='bold')
    ax1.set_title(f'Кумулятивные траты рекламодателя {advertiser_id} в период {period}\n' + 
                  f'Использовано бюджета: {final_cost / budget * 100:.2f}%', 
                  fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=11, loc='upper left')
    
    # График 2: Траты на каждом шаге и кумулятивные клики
    ax2_twin = ax2.twinx()
    
    # Столбчатая диаграмма трат на каждом шаге
    ax2.bar(cost_data['time_step'], cost_data['step_cost'], 
            width=1, alpha=0.6, color='#A23B72', label='Траты за шаг')
    
    # Линия кумулятивных кликов
    ax2_twin.plot(cost_data['time_step'], cost_data['cumulative_clicks'], 
                  linewidth=2, color='#F18F01', marker='o', markersize=2, 
                  alpha=0.8, label='Кумулятивные клики')
    
    ax2.set_xlabel('Временной шаг (time_step_index)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Траты за шаг', fontsize=11, color='#A23B72', fontweight='bold')
    ax2_twin.set_ylabel('Кумулятивные клики', fontsize=11, color='#F18F01', fontweight='bold')
    ax2.set_title('Детализация: траты за каждый шаг и накопленные клики', 
                  fontsize=13, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='x')
    
    # Настройка легенды
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    
    # Цвета осей
    ax2.tick_params(axis='y', labelcolor='#A23B72')
    ax2_twin.tick_params(axis='y', labelcolor='#F18F01')
    
    plt.tight_layout()
    
    # Сохранение графика
    output_file = f'advertiser_{advertiser_id}_period_{period}_cumulative_cost.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nГрафик сохранен в файл: {output_file}")
    
    plt.show()

def parse_arguments():
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description='Анализ кумулятивных трат рекламодателя',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Примеры использования:
  python plot_cumulative_cost.py --advertiser 0 --period 0
  python plot_cumulative_cost.py -a 5 -p 2
  python plot_cumulative_cost.py --list -p 0
        '''
    )
    
    parser.add_argument('-a', '--advertiser', type=int, default=DEFAULT_ADVERTISER_ID,
                        help=f'ID рекламодателя для анализа (по умолчанию: {DEFAULT_ADVERTISER_ID})')
    parser.add_argument('-p', '--period', type=int, default=DEFAULT_PERIOD,
                        help=f'Номер периода (дня) для анализа (0-5) (по умолчанию: {DEFAULT_PERIOD})')
    parser.add_argument('-l', '--list', action='store_true',
                        help='Показать список доступных рекламодателей и выйти')
    
    return parser.parse_args()

def main():
    """Основная функция."""
    args = parse_arguments()
    
    # Формирование имени файла
    data_file = f'data/bidding_period_{args.period}.csv'
    
    # Проверка существования файла
    if not Path(data_file).exists():
        print(f"❌ Ошибка: файл {data_file} не найден!")
        print(f"Доступные периоды: 0-5")
        return
    
    # Загрузка данных
    df = load_data(data_file)
    
    # Вывод доступных рекламодателей
    unique_advertisers = sorted(df['advertiser_id'].unique())
    print(f"\nДоступные рекламодатели: {unique_advertisers}")
    
    # Если указан флаг --list, выходим
    if args.list:
        print(f"\nВсего рекламодателей: {len(unique_advertisers)}")
        return
    
    # Проверка существования рекламодателя
    if args.advertiser not in unique_advertisers:
        print(f"\n❌ Ошибка: рекламодатель {args.advertiser} не найден в периоде {args.period}!")
        print(f"Доступные рекламодатели: {unique_advertisers}")
        return
    
    # Расчет кумулятивных трат
    cost_data, budget = calculate_cumulative_cost(df, args.advertiser)
    
    # Построение графика
    plot_cumulative_cost(cost_data, args.advertiser, args.period, budget)
    
    # Сохранение обработанных данных
    output_csv = f'advertiser_{args.advertiser}_period_{args.period}_cumulative_cost.csv'
    cost_data.to_csv(output_csv, index=False)
    print(f"Обработанные данные сохранены в: {output_csv}")

if __name__ == '__main__':
    main()

