#!/usr/bin/env python3
"""
Скрипт для построения графика зависимости конверсионности от времени для одного рекламодателя.
Конверсионность = отношение кликов к показам (CTR - Click Through Rate).

Использование:
    python plot_conversion_rate.py --advertiser 0 --period 0 --window 60
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path

# Настройки по умолчанию
DEFAULT_PERIOD = 0  # Период (день) для анализа
DEFAULT_ADVERTISER_ID = 0  # ID рекламодателя для анализа
DEFAULT_TIME_WINDOW = 60  # Размер окна для сглаживания (в time steps)

def load_data(file_path):
    """Загрузка данных из CSV файла."""
    print(f"Загрузка данных из {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Загружено {len(df)} записей")
    print(f"Уникальных рекламодателей: {df['advertiser_id'].nunique()}")
    print(f"Диапазон времени: {df['time_step_index'].min()} - {df['time_step_index'].max()}")
    return df

def calculate_conversion_rate(df, advertiser_id, time_window=60):
    """
    Рассчитать конверсионность (CTR) для заданного рекламодателя.
    
    Args:
        df: DataFrame с данными
        advertiser_id: ID рекламодателя
        time_window: размер окна для группировки временных шагов
    
    Returns:
        DataFrame с временем и конверсионностью
    """
    # Фильтрация данных по рекламодателю
    advertiser_data = df[df['advertiser_id'] == advertiser_id].copy()
    
    # Группировка по временным окнам
    advertiser_data['time_window'] = (advertiser_data['time_step_index'] // time_window) * time_window
    
    # Агрегация: подсчет общего числа показов и кликов в каждом временном окне
    conversion_data = advertiser_data.groupby('time_window').agg({
        'is_click': ['sum', 'count'],  # sum - количество кликов, count - количество показов
        'cost': 'sum',  # общие затраты
        'is_pay': 'sum'  # количество оплаченных показов
    }).reset_index()
    
    # Упрощение названий колонок
    conversion_data.columns = ['time_step', 'clicks', 'impressions', 'total_cost', 'paid_impressions']
    
    # Расчет CTR (Click Through Rate) - конверсионность
    conversion_data['ctr'] = (conversion_data['clicks'] / conversion_data['impressions'] * 100).fillna(0)
    
    # Расчет дополнительных метрик
    conversion_data['avg_cost_per_impression'] = (conversion_data['total_cost'] / conversion_data['impressions']).fillna(0)
    conversion_data['paid_rate'] = (conversion_data['paid_impressions'] / conversion_data['impressions'] * 100).fillna(0)
    
    print(f"\nСтатистика:")
    print(f"Средний CTR: {conversion_data['ctr'].mean():.4f}%")
    print(f"Мин CTR: {conversion_data['ctr'].min():.4f}%")
    print(f"Макс CTR: {conversion_data['ctr'].max():.4f}%")
    print(f"Всего кликов: {conversion_data['clicks'].sum()}")
    print(f"Всего показов: {conversion_data['impressions'].sum()}")
    
    return conversion_data

def plot_conversion_rate(conversion_data, advertiser_id, time_window):
    """
    Построение графика конверсионности от времени.
    
    Args:
        conversion_data: DataFrame с данными о конверсии
        advertiser_id: ID рекламодателя
        time_window: размер временного окна
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # График 1: CTR (конверсионность) от времени
    ax1.plot(conversion_data['time_step'], conversion_data['ctr'], 
             linewidth=2, color='#2E86AB', marker='o', markersize=4, alpha=0.7)
    ax1.fill_between(conversion_data['time_step'], conversion_data['ctr'], 
                      alpha=0.3, color='#2E86AB')
    ax1.axhline(y=conversion_data['ctr'].mean(), color='red', linestyle='--', 
                linewidth=2, label=f'Средний CTR: {conversion_data["ctr"].mean():.4f}%')
    
    ax1.set_xlabel('Временной шаг', fontsize=12, fontweight='bold')
    ax1.set_ylabel('CTR (Click Through Rate), %', fontsize=12, fontweight='bold')
    ax1.set_title(f'Конверсионность рекламодателя {advertiser_id} в течение дня\n' + 
                  f'(окно агрегации: {time_window} временных шагов)', 
                  fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10)
    
    # График 2: Количество показов и кликов
    ax2_twin = ax2.twinx()
    
    bar_width = time_window * 0.4
    ax2.bar(conversion_data['time_step'] - bar_width/2, conversion_data['impressions'], 
            width=bar_width, alpha=0.6, color='#A23B72', label='Показы')
    ax2_twin.bar(conversion_data['time_step'] + bar_width/2, conversion_data['clicks'], 
                 width=bar_width, alpha=0.6, color='#F18F01', label='Клики')
    
    ax2.set_xlabel('Временной шаг', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Количество показов', fontsize=11, color='#A23B72', fontweight='bold')
    ax2_twin.set_ylabel('Количество кликов', fontsize=11, color='#F18F01', fontweight='bold')
    ax2.set_title('Распределение показов и кликов по времени', 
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
    output_file = f'advertiser_{advertiser_id}_conversion_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nГрафик сохранен в файл: {output_file}")
    
    plt.show()

def parse_arguments():
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description='Анализ конверсионности рекламодателя по временным периодам',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Примеры использования:
  # Анализ рекламодателя 0 в периоде 0 с окном 60 шагов
  python plot_conversion_rate.py --advertiser 0 --period 0 --window 60
  
  # Анализ рекламодателя 5 в периоде 2
  python plot_conversion_rate.py -a 5 -p 2
  
  # Посмотреть список доступных рекламодателей
  python plot_conversion_rate.py --list
        '''
    )
    
    parser.add_argument('-a', '--advertiser', type=int, default=DEFAULT_ADVERTISER_ID,
                        help=f'ID рекламодателя для анализа (по умолчанию: {DEFAULT_ADVERTISER_ID})')
    parser.add_argument('-p', '--period', type=int, default=DEFAULT_PERIOD,
                        help=f'Номер периода (дня) для анализа (0-5) (по умолчанию: {DEFAULT_PERIOD})')
    parser.add_argument('-w', '--window', type=int, default=DEFAULT_TIME_WINDOW,
                        help=f'Размер временного окна для агрегации (по умолчанию: {DEFAULT_TIME_WINDOW})')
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
    print(f"\nДоступные рекламодатели: {unique_advertisers[:20]}")
    if len(unique_advertisers) > 20:
        print(f"... и еще {len(unique_advertisers) - 20}")
    
    # Если указан флаг --list, выходим
    if args.list:
        print(f"\nВсего рекламодателей: {len(unique_advertisers)}")
        return
    
    # Проверка существования рекламодателя
    if args.advertiser not in unique_advertisers:
        print(f"\n❌ Ошибка: рекламодатель {args.advertiser} не найден в периоде {args.period}!")
        print(f"Доступные рекламодатели: {unique_advertisers}")
        return
    
    # Расчет конверсионности
    conversion_data = calculate_conversion_rate(df, args.advertiser, args.window)
    
    # Построение графика
    plot_conversion_rate(conversion_data, args.advertiser, args.window)
    
    # Сохранение обработанных данных
    output_csv = f'advertiser_{args.advertiser}_period_{args.period}_conversion_data.csv'
    conversion_data.to_csv(output_csv, index=False)
    print(f"Обработанные данные сохранены в: {output_csv}")

if __name__ == '__main__':
    main()

