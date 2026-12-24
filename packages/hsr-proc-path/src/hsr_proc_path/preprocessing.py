"""Общая радиометрическая предобработка спектрального куба.

Подготовка кадра перед обратной задачей, общая для обоих пайплайнов (только
numpy):

1. перевод яркостей в линейный свет - кадры RAW уже линейны, кадры JPG проходят
   обратную тоновую кривую и снятие усиления краёв камеры;
2. оценка полинома плоского поля по нормированным координатам кадра;
3. исключение тонких тёмных структур кожи (складок и волос) по ближнему ИК и
   гауссово сглаживание через FFT без размазывания исключённых пикселей;
4. перевод отражения в оптическую плотность с опциональным вычитанием
   паразитной засветки и билинейный возврат прореженных карт к полному размеру.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]

#: Нижняя граница отражения перед логарифмом.
MIN_REFLECTANCE = 1e-4

#: Полосы, по которым ищутся складки кожи: в ближнем ИК кровь почти прозрачна.
LINE_BANDS_NM = (888, 939)


# ── Сглаживание ──────────────────────────────────────────────────────────────


def gaussian_blur(image: Array, sigma: float) -> Array:
    """Гауссово сглаживание по двум последним осям через FFT.

    Края зеркалятся на 4σ, чтобы свёртка не замыкала кадр в тор. Свёртка
    скользящим окном, как в ``segmentation.gaussian_blur``, на кадре 1280x720
    при σ ≈ 13 держала бы в памяти ~0,6 ГБ на одну полосу.
    """
    result = np.asarray(image, dtype=np.float64)
    if sigma <= 0.0:
        return result
    for axis in (-2, -1):
        result = _blur_axis(result, sigma, axis)
    return result


def _blur_axis(values: Array, sigma: float, axis: int) -> Array:
    """Сгладить вдоль одной оси."""
    length = values.shape[axis]
    pad = min(int(np.ceil(4.0 * sigma)), length - 1)
    widths = [(0, 0)] * values.ndim
    widths[axis] = (pad, pad)
    padded = np.pad(values, widths, mode="reflect") if pad > 0 else values
    size = padded.shape[axis]
    frequencies = np.fft.rfftfreq(size)
    transfer = np.exp(-2.0 * (np.pi * sigma * frequencies) ** 2)
    shape = [1] * values.ndim
    shape[axis] = transfer.size
    spectrum = np.fft.rfft(padded, axis=axis) * transfer.reshape(shape)
    blurred = np.fft.irfft(spectrum, n=size, axis=axis)
    return np.take(blurred, np.arange(pad, pad + length), axis=axis)


def dark_line_weights(reflectance: Array, sigma: float, threshold: float) -> Array:
    """Вес 0 для тонких тёмных структур кожи, 1 - для остального.

    Складки и волосы темнят все полосы почти одинаково (ΔOD ≈ 0,017 на 450 нм
    и ≈ 0,008 в ИК) - это рельеф, а не кровь. Пиксель исключается, если он
    темнее среднего по окрестности ``sigma`` больше чем на (1 − threshold).
    """
    contrast = gaussian_blur(reflectance, 1.0) / np.maximum(gaussian_blur(reflectance, sigma), 1e-9)
    return np.asarray(contrast >= threshold, dtype=np.float64)


def weighted_blur(cube: Array, weights: Array, sigma: float) -> Array:
    """Сглаживание только по пикселям с весом (нормированная свёртка).

    Исключённые пиксели получают среднее соседей, а не свои значения, поэтому
    складки не размазываются по карте.
    """
    numerator = gaussian_blur(np.asarray(cube, dtype=np.float64) * weights, sigma)
    denominator = gaussian_blur(weights, sigma)
    return numerator / np.maximum(denominator, 1e-3)


# ── Линейный свет и белый эталон ─────────────────────────────────────────────


def polynomial_design(height: int, width: int, degree: int) -> Array:
    """Одночлены по нормированным координатам кадра, (термы, H*W).

    Координаты центров пикселей отображаются в [-1, 1], поэтому одни и те же
    коэффициенты годятся для кадра RAW (768x432) и JPG (1280x720).
    """
    y = (np.arange(height) + 0.5) / height * 2.0 - 1.0
    x = (np.arange(width) + 0.5) / width * 2.0 - 1.0
    yy, xx = np.meshgrid(y, x, indexing="ij")
    terms = [(i, total - i) for total in range(degree + 1) for i in range(total + 1)]
    return np.stack([(xx**i * yy**j).ravel() for i, j in terms])


def evaluate_polynomial(coefficients: Array, height: int, width: int, degree: int) -> Array:
    """exp(полином) на сетке кадра, (полосы, H, W)."""
    design = polynomial_design(height, width, degree)
    values = np.exp(np.asarray(coefficients, dtype=np.float64) @ design)
    return np.asarray(values, dtype=np.float64).reshape(-1, height, width)


def linearize_jpeg(cube: Array, tables: Array, shading: Array, degree: int) -> Array:
    """Кадры JPG рабочего места (0..1 = уровень/255) в линейный свет.

    Камера применяет тоновую кривую (≈ raw^0,5), а до неё поднимает края кадра
    на 20-50% (коррекция виньетирования). Таблица возвращает свет по уровню,
    полином ``shading`` снимает усиление краёв.
    """
    levels = np.clip(np.rint(np.asarray(cube) * 255.0), 0, tables.shape[1] - 1).astype(np.intp)
    linear = np.stack([tables[band][levels[band]] for band in range(levels.shape[0])])
    return linear / evaluate_polynomial(shading, levels.shape[1], levels.shape[2], degree)


def optical_density(reflectance: Array, stray_light: float = 0.0) -> Array:
    """OD = −log10(max(отражение − засветка, MIN_REFLECTANCE))."""
    corrected = np.asarray(reflectance, dtype=np.float64) - float(stray_light)
    return -np.log10(np.maximum(corrected, MIN_REFLECTANCE))


# ── Масштабирование карт и шкала показа ──────────────────────────────────────


def upsample_bilinear(grid: Array, target_height: int, target_width: int) -> Array:
    """Вернуть прореженную 2D-карту к полному размеру кадра билинейно.

    После гауссова сглаживания с σ ≥ 4 пикселей спектр карты ограничен по
    частоте, поэтому обратная задача решается на прореженной сетке с шагом
    до σ/2 и восстанавливается обратно без ступенек.
    """
    arr = np.asarray(grid, dtype=np.float64)
    src_h, src_w = arr.shape
    if src_h == target_height and src_w == target_width:
        return arr

    y = np.linspace(0.0, src_h - 1, target_height)
    x = np.linspace(0.0, src_w - 1, target_width)
    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]

    top = (1.0 - wx) * arr[y0[:, None], x0[None, :]] + wx * arr[y0[:, None], x1[None, :]]
    bot = (1.0 - wx) * arr[y1[:, None], x0[None, :]] + wx * arr[y1[:, None], x1[None, :]]
    return np.asarray((1.0 - wy) * top + wy * bot, dtype=np.float64)


def display_index(
    saturation: Array,
    anchors: tuple[float, float],
    *,
    values: tuple[float, float] = (85.0, 98.0),
    limits: tuple[float, float] = (80.0, 100.0),
) -> Array:
    """Перевести сатурацию в условную шкалу показа.

    Линейное отображение по двум якорям: ``anchors[0]`` → ``values[0]``,
    ``anchors[1]`` → ``values[1]``; обрезка по ``limits``. Распределение и
    порядок снимков задаёт физика, якоря - только где на шкале оказаться.
    """
    low, high = anchors
    scaled = values[0] + (np.asarray(saturation) - low) * (values[1] - values[0]) / (high - low)
    return np.clip(scaled, *limits)
