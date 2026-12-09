"""Воспроизведение проблемы воспроизводимости.

Проверяем три конфигурации, описанные рецензентом:
  1. Один генератор, последовательно: банк → регион
  2. Legacy np.random.seed(42) (global-state API)
  3. Отдельные генераторы с seed=42 для обоих

Плюс текущая (ошибочная) конфигурация скрипта: seed=42 для банка, seed=43 для регионала.
"""
import numpy as np
import math
from math import sqrt

LAMBDA_LARGE = 8.0
LAMBDA_REGIONAL = 1.5
THRESHOLD = 3
N_LARGE = 1000
N_REGIONAL = 300


def effective(epi):
    return int((epi >= THRESHOLD).sum())


def clip1(x):
    return np.clip(x, 1, None)


print("=" * 72)
print("Конфигурация 1: ОДИН генератор default_rng(42), последовательно")
rng = np.random.default_rng(42)
epi_large = clip1(rng.poisson(LAMBDA_LARGE, N_LARGE))
epi_regional = clip1(rng.poisson(LAMBDA_REGIONAL, N_REGIONAL))
print(f"  банк: {effective(epi_large)}/{N_LARGE} = {effective(epi_large)/N_LARGE:.3%}")
print(f"  регион: {effective(epi_regional)}/{N_REGIONAL} = {effective(epi_regional)/N_REGIONAL:.3%}")

print("\nКонфигурация 2: legacy np.random.seed(42), np.random.poisson")
np.random.seed(42)
epi_large = clip1(np.random.poisson(LAMBDA_LARGE, N_LARGE))
epi_regional = clip1(np.random.poisson(LAMBDA_REGIONAL, N_REGIONAL))
print(f"  банк: {effective(epi_large)}/{N_LARGE} = {effective(epi_large)/N_LARGE:.3%}")
print(f"  регион: {effective(epi_regional)}/{N_REGIONAL} = {effective(epi_regional)/N_REGIONAL:.3%}")

print("\nКонфигурация 3: ОТДЕЛЬНЫЕ генераторы default_rng(42) для обоих")
rng1 = np.random.default_rng(42)
rng2 = np.random.default_rng(42)
epi_large = clip1(rng1.poisson(LAMBDA_LARGE, N_LARGE))
epi_regional = clip1(rng2.poisson(LAMBDA_REGIONAL, N_REGIONAL))
print(f"  банк: {effective(epi_large)}/{N_LARGE} = {effective(epi_large)/N_LARGE:.3%}")
print(f"  регион: {effective(epi_regional)}/{N_REGIONAL} = {effective(epi_regional)/N_REGIONAL:.3%}")

print("\nТекущая (ошибочная) конфигурация скрипта: seed=42 банк, seed=43 регион")
rng1 = np.random.default_rng(42)
rng2 = np.random.default_rng(43)
epi_large = clip1(rng1.poisson(LAMBDA_LARGE, N_LARGE))
epi_regional = clip1(rng2.poisson(LAMBDA_REGIONAL, N_REGIONAL))
print(f"  банк: {effective(epi_large)}/{N_LARGE} = {effective(epi_large)/N_LARGE:.3%}")
print(f"  регион: {effective(epi_regional)}/{N_REGIONAL} = {effective(epi_regional)/N_REGIONAL:.3%}")

print("\n" + "=" * 72)
print("Теоретические значения P(X >= 3 | lambda) по формуле Пуассона:")
for lam in [LAMBDA_LARGE, LAMBDA_REGIONAL]:
    # P(X < 3) = e^-lam * (1 + lam + lam^2/2)
    p_less = math.exp(-lam) * (1 + lam + lam**2 / 2)
    p_at_least = 1 - p_less
    print(f"  lambda={lam}: P(X>=3) = {p_at_least:.4%}")
print(f"  Теоретический коэффициент падения: {(1 - math.exp(-LAMBDA_LARGE)*(1+LAMBDA_LARGE+LAMBDA_LARGE**2/2)) / (1 - math.exp(-LAMBDA_REGIONAL)*(1+LAMBDA_REGIONAL+LAMBDA_REGIONAL**2/2)):.3f}x")

print("\n95% ДИ (нормальная аппроксимация) для регионала при n=300:")
# Берём диапазон наблюдаемых p: 0.17..0.22
for p in [0.17, 0.19, 0.20, 0.21, 0.22]:
    se = sqrt(p * (1 - p) / N_REGIONAL)
    ci_low = p - 1.96 * se
    ci_high = p + 1.96 * se
    print(f"  p={p:.2f}: ±{1.96*se:.4f} ({1.96*se*100:.2f} п.п.) → [{ci_low:.3%}, {ci_high:.3%}]")
