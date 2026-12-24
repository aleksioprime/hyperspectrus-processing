"""Пайплайн 1: итеративное восстановление концентраций с переменным путём.

В мутной рассеивающей среде эффективная длина пути света L(a) = −∂ ln R / ∂ μa
сильно укорачивается с ростом поглощения, поэтому оптическая плотность
нелинейна по концентрации и закон Бугера с постоянным путём занижает высокие
концентрации гемоглобина и билирубина.

Здесь реализован единый векторизованный метод Гаусса-Ньютона по
дифференциальному пути ∂OD/∂a (только numpy, без scipy):

1. на каждом шаге прямая модель вычисляется на тонкой сетке длин волн и
   интегрируется в отражении по реальному спектру излучения каждого светодиода
   (логарифм не коммутирует с интегралом по полосе, а на 450 и 517 нм и
   экстинкция, и путь меняются в разы внутри одной полосы);
2. линеаризованная задача с неотрицательными концентрациями c ≥ 0 и свободным
   попиксельным сдвигом b решается точно перебором 2^K активных множеств
   (условия Каруша-Куна-Таккера) с масштабированием Якоби;
3. источник пути сменный: замкнутая гамма-модель ``GammaPath`` (три приборные
   константы L0, κ, q ≥ 0) или предрассчитанная 1D-таблица Монте-Карло
   ``MCPath`` вдоль откалиброванного фона прибора;
4. по финальному якобиану оцениваются RMS невязка по полосам и попиксельная
   стандартная ошибка концентраций (граница Крамера-Рао).

Единицы: экстинкция ε - десятичная, М⁻¹·см⁻¹; концентрации c возвращаются в
мкМ; длина пути - в см.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]

#: Перевод между десятичной оптической плотностью и натуральным поглощением.
LN10 = float(np.log(10.0))


# ── Модули оптического пути ──────────────────────────────────────────────────


class PathModule(Protocol):
    """Сменный модуль оптического пути: возвращает (OD, ∂OD/∂a) на тонкой сетке."""

    def optical_density(
        self, absorption: Array, mask: Array | None = None
    ) -> tuple[Array, Array]:
        """Вернуть оптическую плотность и дифференциальный путь по a (см⁻¹)."""
        ...


@dataclass(frozen=True)
class GammaPath:
    """Гамма-распределение длин пробега фотонов (замкнутая форма, q ≥ 0).

    Модель OD(λ) = (κ / ln 10) · ln(1 + ln 10 · L(λ) · a / κ) при κ → ∞
    переходит в обычный закон Бугера, а при конечном κ воспроизводит плавное
    укорочение пути. При нормировке на бланк с собственным поглощением воды
    семейство замкнуто: базовый путь просто масштабируется без новых параметров.
    """

    base_path_cm: Array
    """Средний путь при нулевом добавочном поглощении на тонкой сетке, см."""

    kappa: float
    """Параметр формы κ > 0 гамма-распределения пробегов."""

    @classmethod
    def from_constants(
        cls,
        grid_nm: Array,
        path_cm: float,
        kappa: float,
        q: float,
        *,
        mua_blank: Array | None = None,
        ref_nm: float = 600.0,
    ) -> GammaPath:
        """Собрать гамма-модель из приборных констант (L0, κ, q ≥ 0).

        Ограничение q ≥ 0 отражает спад рассеяния с длиной волны: путь в
        мутной среде растёт к ближнему ИК и не может укорачиваться туда же.
        """
        base = float(path_cm) * (np.asarray(grid_nm, dtype=np.float64) / ref_nm) ** float(q)
        if mua_blank is not None:
            mua_b = np.clip(np.asarray(mua_blank, dtype=np.float64), 0.0, None)
            base = base / (1.0 + mua_b * base / float(kappa))
        return cls(base_path_cm=base, kappa=float(kappa))

    def optical_density(
        self, absorption: Array, mask: Array | None = None
    ) -> tuple[Array, Array]:
        """Рассчитать OD и дифференциальный путь ∂OD/∂a для гамма-модели."""
        a = np.clip(np.asarray(absorption, dtype=np.float64), 0.0, None)
        base = (self.base_path_cm[mask] if mask is not None else self.base_path_cm)[None, :]
        x = np.maximum(LN10 * base * a / self.kappa, -1.0 + 1e-12)
        od = (self.kappa / LN10) * np.log1p(x)
        slope = base / (1.0 + x)
        return od, slope


@dataclass(frozen=True)
class MCPath:
    """Предрассчитанный путь Монте-Карло L = −∂ ln R / ∂ μa вдоль фона прибора.

    После калибровки фоновых μa_env(λ) и μs'(λ) на стандартах двумерная таблица
    Монте-Карло сводится к одномерной интерполяции по ln(μa) для каждого узла
    сетки: это совпадает с бикубическим сплайном до < 10⁻⁴ OD и не требует scipy.
    """

    log_mua: Array
    """Равномерная сетка ln(μa) в см⁻¹, (G,)."""

    mua_env: Array
    """Фоновое натуральное поглощение среды на тонкой сетке, см⁻¹, (M,)."""

    od_table: Array
    """Таблица OD(λ, μa) относительно фона среды, (M, G)."""

    path_table: Array
    """Таблица дифференциального пути −∂ ln R / ∂ μa в см, (M, G)."""

    def optical_density(
        self, absorption: Array, mask: Array | None = None
    ) -> tuple[Array, Array]:
        """Интерполировать OD и путь Монте-Карло по предрассчитанной 1D-таблице."""
        a = np.clip(np.asarray(absorption, dtype=np.float64), 0.0, None)
        mua_env = self.mua_env[mask] if mask is not None else self.mua_env
        od_tab = self.od_table[mask] if mask is not None else self.od_table
        path_tab = self.path_table[mask] if mask is not None else self.path_table

        mua = mua_env[None, :] + LN10 * a
        mua_min = float(np.exp(self.log_mua[0]))
        mua_max = float(np.exp(self.log_mua[-1]))
        inside = np.clip(mua, mua_min, mua_max)

        step = float(self.log_mua[1] - self.log_mua[0])
        pos = (np.log(inside) - float(self.log_mua[0])) / step
        idx0 = np.clip(np.floor(pos).astype(np.intp), 0, self.log_mua.size - 2)
        frac = np.clip(pos - idx0, 0.0, 1.0)
        idx1 = idx0 + 1

        rows = np.arange(mua_env.size, dtype=np.intp)[None, :]
        od = (1.0 - frac) * od_tab[rows, idx0] + frac * od_tab[rows, idx1]
        slope = (1.0 - frac) * path_tab[rows, idx0] + frac * path_tab[rows, idx1]

        # Ниже нижней границы таблицы OD продолжается линейно по наклону, как в
        # сглаженном сплайне: там поглощение слабое и путь постоянен.
        below = mua < mua_min
        if np.any(below):
            od = np.where(below, od + (slope / LN10) * (mua - inside), od)
        above = mua > mua_max
        if np.any(above):
            slope = np.where(above, 1e-6, slope)
        return od, np.clip(slope, 1e-6, None)


# ── Спектральная модель прибора и шаг Гаусса-Ньютона ─────────────────────────


@dataclass(frozen=True)
class SpectralDesign:
    """Связь тонкой спектральной модели с отсчётами светодиодных полос."""

    led_weights: Array
    """Веса светодиодов на тонкой сетке, (полосы, M); сумма каждой строки равна 1."""

    extinction: Array
    """Десятичные экстинкции хромофоров на тонкой сетке в М⁻¹·см⁻¹, (M, K)."""

    def evaluate(self, concentrations_um: Array, path: PathModule) -> tuple[Array, Array]:
        """Вернуть (OD_pred (N, B), якобиан ∂OD/∂c (N, B, K)) с интеграцией по LED.

        Узлы сетки с нулевым весом по всем выбранным светодиодам отбрасываются:
        на шести ИК-полосах это убирает сине-зелёную половину сетки и ускоряет
        расчёт в 2-3 раза без потери точности.
        """
        active = np.max(self.led_weights, axis=0) > 1e-4
        w_act = self.led_weights[:, active]
        w_act = w_act / np.maximum(w_act.sum(axis=1, keepdims=True), 1e-15)
        ext_act = self.extinction[active, :]

        c = np.asarray(concentrations_um, dtype=np.float64)
        absorption = 1e-6 * (c @ ext_act.T)
        od_fine, slope_fine = path.optical_density(absorption, active)
        # exp(−ln 10 · OD) эквивалентно 10^(−OD), но заметно быстрее в numpy.
        trans = np.exp(-LN10 * od_fine)
        totals = np.maximum(trans @ w_act.T, 1e-15)
        od_pred = -np.log10(totals)

        n_samples, n_bands = totals.shape
        n_chrom = ext_act.shape[1]
        jac = np.empty((n_samples, n_bands, n_chrom), dtype=np.float64)
        for k in range(n_chrom):
            weighted_slope = trans * (slope_fine * (1e-6 * ext_act[:, k])[None, :])
            jac[:, :, k] = (weighted_slope @ w_act.T) / totals
        return od_pred, jac


@dataclass(frozen=True)
class PathFit:
    """Решение итеративной обратной задачи для N пикселей и K хромофоров."""

    concentrations_um: Array
    """Восстановленные концентрации хромофоров в мкМ, (N, K)."""

    offset: Array
    """Свободный попиксельный сдвиг OD (поглощает дрейф усиления и наклон поверхности), (N,)."""

    rms_od: Array
    """Среднеквадратичное расхождение модели и измерения по полосам в OD, (N,)."""

    se_um: Array
    """Попиксельная оценка стандартной ошибки (CRLB) из якобиана в мкМ, (N, K)."""

    iterations: int
    """Наибольшее число итераций Гаусса-Ньютона по чанкам кадра."""


def _active_sets(n_chrom: int) -> tuple[tuple[int, ...], ...]:
    """Все 2^K активных множеств для K неотрицательных концентраций."""
    sets: list[tuple[int, ...]] = []
    for size in range(n_chrom, -1, -1):
        sets.extend(combinations(range(n_chrom), size))
    return tuple(sets)


def _solve_kkt_step(
    jacobian: Array,
    target: Array,
    active_sets: tuple[tuple[int, ...], ...],
) -> tuple[Array, Array]:
    """Точное решение min ||target − J c − b·1||² при c ≥ 0 и свободном сдвиге b.

    При K = 2 или 3 число активных множеств равно 4 или 8: решаются все, и для
    каждого пикселя берётся допустимое решение с наименьшей суммой квадратов
    остатков (оптимум выпуклой задачи по условиям Каруша-Куна-Таккера).
    """
    n_samples, n_bands, n_chrom = jacobian.shape
    ones = np.ones((n_samples, n_bands, 1), dtype=np.float64)

    best_c = np.zeros((n_samples, n_chrom), dtype=np.float64)
    best_b = np.zeros(n_samples, dtype=np.float64)
    best_sse = np.full(n_samples, np.inf, dtype=np.float64)

    for active in active_sets:
        if active:
            design = np.concatenate([jacobian[:, :, list(active)], ones], axis=2)
        else:
            design = ones
        gram = np.einsum("nbi,nbj->nij", design, design)
        rhs = np.einsum("nbi,nb->ni", design, target)

        # Масштабирование Якоби вместо тихоновской добавки: столбцы концентраций
        # имеют порядок ~10⁻⁴ OD/мкМ, а столбец сдвига - единица, поэтому единая
        # регуляризация либо не работает для сдвига, либо смещает концентрации.
        scale = 1.0 / np.sqrt(np.maximum(np.einsum("nii->ni", gram), 1e-300))
        scaled = gram * scale[:, :, None] * scale[:, None, :]
        scaled += 1e-12 * np.eye(gram.shape[1], dtype=np.float64)[None, :, :]
        sol = np.linalg.solve(scaled, (rhs * scale)[..., None])[..., 0] * scale

        cand_c = np.zeros((n_samples, n_chrom), dtype=np.float64)
        if active:
            cand_c[:, list(active)] = sol[:, : len(active)]
        cand_b = sol[:, len(active)]

        res = target - np.einsum("nbk,nk->nb", jacobian, cand_c) - cand_b[:, None]
        sse = np.sum(res * res, axis=1)
        feasible = np.all(cand_c >= -1e-9, axis=1)
        better = feasible & (sse < best_sse)
        if np.any(better):
            best_c[better] = cand_c[better]
            best_b[better] = cand_b[better]
            best_sse[better] = sse[better]

    return np.clip(best_c, 0.0, 5000.0), best_b


def _estimate_se(jacobian: Array, rms_od: Array) -> Array:
    """Попиксельная оценка неопределённости из диагонали (J_aug^T J_aug)⁻¹."""
    n_samples, n_bands, n_chrom = jacobian.shape
    ones = np.ones((n_samples, n_bands, 1), dtype=np.float64)
    aug = np.concatenate([jacobian, ones], axis=2)
    gram = np.einsum("nbi,nbj->nij", aug, aug)
    scale = 1.0 / np.sqrt(np.maximum(np.einsum("nii->ni", gram), 1e-300))
    scaled = gram * scale[:, :, None] * scale[:, None, :]
    scaled += 1e-10 * np.eye(n_chrom + 1, dtype=np.float64)[None, :, :]
    inv_scaled = np.linalg.inv(scaled)
    diag = np.einsum("nii->ni", inv_scaled)[:, :n_chrom] * (scale[:, :n_chrom] ** 2)
    return np.asarray(rms_od[:, None] * np.sqrt(np.maximum(diag, 0.0)), dtype=np.float64)


def solve_iterative_path(
    od_measured: Array,
    design: SpectralDesign,
    path: PathModule,
    *,
    max_iter: int = 8,
    damping: float = 0.85,
    tol_um: float = 0.1,
    init_um: Array | None = None,
    chunk_size: int = 32768,
) -> PathFit:
    """Решить обратную задачу для (N, B) спектров OD итерациями Гаусса-Ньютона.

    Кадр обрабатывается чанками ``chunk_size``, чтобы не раздувать пиковую
    память при вычислении якобиана. Демпфирование ``damping`` сглаживает
    колебания на границе активных множеств c ≥ 0.
    """
    od = np.asarray(od_measured, dtype=np.float64)
    n_samples, _ = od.shape
    n_chrom = design.extinction.shape[1]
    active_sets = _active_sets(n_chrom)

    out_c = np.empty((n_samples, n_chrom), dtype=np.float64)
    out_b = np.empty(n_samples, dtype=np.float64)
    out_rms = np.empty(n_samples, dtype=np.float64)
    out_se = np.empty((n_samples, n_chrom), dtype=np.float64)
    max_used_iter = 0

    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        od_chunk = od[start:stop]
        m = stop - start
        if init_um is None:
            c = np.full((m, n_chrom), 50.0, dtype=np.float64)
        else:
            c = np.broadcast_to(np.asarray(init_um, dtype=np.float64), (m, n_chrom)).copy()

        b = np.zeros(m, dtype=np.float64)
        used = 0
        for it in range(1, max_iter + 1):
            used = it
            od_pred, jac = design.evaluate(c, path)
            target = od_chunk - od_pred + np.einsum("nbk,nk->nb", jac, c)
            cand_c, b = _solve_kkt_step(jac, target, active_sets)
            step = cand_c - c
            c = np.clip(c + damping * step, 0.0, 5000.0)
            if float(np.max(np.abs(step))) < tol_um:
                break

        od_final, jac_final = design.evaluate(c, path)
        b = np.mean(od_chunk - od_final, axis=1)
        res = od_chunk - od_final - b[:, None]
        rms = np.sqrt(np.mean(res * res, axis=1))
        se = _estimate_se(jac_final, rms)

        out_c[start:stop] = c
        out_b[start:stop] = b
        out_rms[start:stop] = rms
        out_se[start:stop] = se
        max_used_iter = max(max_used_iter, used)

    return PathFit(
        concentrations_um=out_c,
        offset=out_b,
        rms_od=out_rms,
        se_um=out_se,
        iterations=max_used_iter,
    )
