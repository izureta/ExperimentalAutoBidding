 п#!/bin/bash
echo "=========================================="
echo "Статус симуляции BiCB"
echo "=========================================="
if ps aux | grep "run_bicb_simulation.py" | grep -v grep > /dev/null; then
    echo "✅ Процесс работает:"
    ps aux | grep "run_bicb_simulation.py" | grep -v grep | awk '{print "   PID:", $2, "CPU:", $3"%", "MEM:", $4"%", "TIME:", $10}'
else
    echo "❌ Процесс завершён"
fi
echo ""
echo "📄 Лог (последние 15 строк):"
echo "----------------------------------------"
tail -15 bicb_simulation.log 2>/dev/null | grep -E "(Шаг|РЕЗУЛЬТАТ|Потрачено|сохранены)" || echo "   (пусто)"
echo "----------------------------------------"
echo "Размер лога: $(ls -lh bicb_simulation.log 2>/dev/null | awk '{print $5}' || echo '0')"
echo ""
if [ -f "bicb_advertiser_1_period_0_results.csv" ]; then
    echo "✅ Результат готов: bicb_advertiser_1_period_0_results.csv"
    echo "   Строк: $(wc -l < bicb_advertiser_1_period_0_results.csv)"
else
    echo "⏳ Результат ещё не готов"
fi
echo "=========================================="

