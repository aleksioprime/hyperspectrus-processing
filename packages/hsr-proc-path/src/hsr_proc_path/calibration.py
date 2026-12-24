"""Константы прибора: белый эталон, спектры LED, таблицы MC и модель кожи.

Лежат в ``device_208_path.npz`` рядом с кодом и едут в колесе вместе с пакетом.
Собираются в репозитории ``multispec`` (``scripts/export_hsr_path_constants.py``)
из калибровки прибора в 208, измеренных спектров восьми светодиодов, таблиц
Монте-Карло ``mc_table_final_msi.npz``, фантомного планшета 12.08, двухслойного
двойника кожи ``mcskin`` и пробы с окклюзией 30.09.2026. Файл читается один раз
при импорте; во время обработки диск не трогается.

Константы привязаны к настройкам съёмки и геометрии насадки: экспозиция,
скважности светодиодов, обработка JPG в камере и оптическая геометрия. Сменился
прибор или настройки - калибровку нужно пересобрать.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]

#: Файл констант прибора и предрассчитанных моделей внутри пакета.
DEVICE_FILE = "device_208_path.npz"


@dataclass(frozen=True)
class DevicePathCalibration:
    """Всё, что расчёт знает о приборе, его спектрах и калибровочных моделях."""

    wavelengths_nm: tuple[int, ...]
    """Номинальные длины волн светодиодов прибора в нм."""

    degree: int
    """Степень двумерного полинома плоского поля и виньетирования JPG."""

    flat_field: Array
    """Полином log белого эталона на полосу, (полосы, термы); свет в долях размаха сенсора."""

    jpeg_tables: Array
    """Уровень JPG → линейный свет, (полосы, 256)."""

    jpeg_shading: Array
    """Полином log усиления краёв кадра в JPG, (полосы, термы)."""

    smoothing_fraction: float
    """σ сглаживания в долях ширины кадра."""

    line_threshold: float
    """Порог местного ИК-контраста, ниже которого пиксель считается складкой кожи."""

    stray_light_default: float
    """Уровень паразитной засветки, вычитаемый из отражения по умолчанию."""

    grid_nm: Array
    """Тонкая сетка длин волн (400-1000 нм, шаг 5 нм) для интеграции по LED."""

    led_weights: Array
    """Нормированные спектры излучения восьми светодиодов на ``grid_nm``, (8, M)."""

    ext_hbo2: Array
    """Десятичный молярный коэффициент экстинкции HbO2 на ``grid_nm``, М⁻¹·см⁻¹."""

    ext_hb: Array
    """Десятичный молярный коэффициент экстинкции Hb на ``grid_nm``, М⁻¹·см⁻¹."""

    ext_br: Array
    """Десятичный молярный коэффициент экстинкции билирубина на ``grid_nm``, М⁻¹·см⁻¹."""

    ext_hb_phantom: Array
    """Экстинкция фантомного стока Hb (с долей метгемоглобина) на ``grid_nm``, М⁻¹·см⁻¹."""

    mua_water: Array
    """Натуральный коэффициент поглощения воды на ``grid_nm``, см⁻¹."""

    gamma_path_cm: float
    """Средний путь L0 гамма-модели при нулевом добавочном поглощении (600 нм), см."""

    gamma_kappa: float
    """Параметр формы κ гамма-распределения длин пробега фотонов."""

    gamma_q: float
    """Показатель степенной зависимости пути от длины волны q ≥ 0."""

    mc_log_mua: Array
    """Равномерная сетка ln(μa) для 1D-интерполяции таблиц Монте-Карло, (G,)."""

    mc_mua_env: Array
    """Откалиброванное фоновое поглощение среды на ``grid_nm``, см⁻¹."""

    mc_od_table: Array
    """Предрассчитанная оптическая плотность OD(λ, μa) из таблицы Монте-Карло, (M, G)."""

    mc_path_table: Array
    """Предрассчитанный дифференциальный путь −d ln R / d μa из таблицы Монте-Карло, (M, G)."""

    skin_feat_mean: Array
    """Среднее центрированной OD по обучающей выборке двойника кожи, (8,)."""

    skin_feat_std: Array
    """Стандартное отклонение центрированной OD для нормировки входа RBF, (8,)."""

    skin_rbf_centers: Array
    """Центры радиальных базисных функций в нормированном пространстве OD, (256, 8)."""

    skin_rbf_gammas: Array
    """Ширины γ ядер RBF отдельно для Br, ln(THb) и StO2, (3,)."""

    skin_rbf_w: Array
    """Веса RBF-декодера для Br, ln(THb) и StO2, (256, 3)."""

    skin_rbf_b: Array
    """Свободные члены RBF-декодера для Br, ln(THb) и StO2, (3,)."""

    skin_ood_mean: Array
    """Среднее облака двойника кожи по центрированной OD для проверки OOD, (8,)."""

    skin_ood_inv_cov: Array
    """Обратная ковариационная матрица облака двойника для расстояния Махаланобиса, (8, 8)."""

    skin_ood_threshold: float
    """Порог квадрата расстояния Махаланобиса (99,5-й перцентиль двойника кожи)."""

    anchors_raw: tuple[float, float]
    """Сатурация, которая показывается как 85 и как 98, при входе RAW."""

    anchors_jpeg: tuple[float, float]
    """То же при входе JPG."""

    thb_scale: tuple[float, float]
    """Пределы показа карты THb в режиме ``gamma_oxy``, мкМ."""

    br_scale: tuple[float, float]
    """Пределы показа карты билирубина, мкМ."""

    source: str
    """Откуда взяты константы и модели, для пояснения врачу и журнала."""

    def rows(self, wavelengths: Sequence[int]) -> list[int]:
        """Строки констант для перечисленных длин волн, в их порядке."""
        return [self.wavelengths_nm.index(wavelength) for wavelength in wavelengths]


def load(name: str = DEVICE_FILE) -> DevicePathCalibration:
    """Прочитать константы прибора и таблицы моделей из данных пакета."""
    payload = resources.files(__package__).joinpath(name).read_bytes()
    with np.load(io.BytesIO(payload)) as data:
        source_dict = json.loads(str(data["source"]))
        gamma = np.asarray(data["gamma_params"], dtype=np.float64)
        return DevicePathCalibration(
            wavelengths_nm=tuple(int(v) for v in data["wavelengths_nm"]),
            degree=int(data["polynomial_degree"]),
            flat_field=np.array(data["flat_field"], dtype=np.float64),
            jpeg_tables=np.array(data["jpeg_tables"], dtype=np.float64),
            jpeg_shading=np.array(data["jpeg_shading"], dtype=np.float64),
            smoothing_fraction=float(data["smoothing_fraction"]),
            line_threshold=float(data["line_threshold"]),
            stray_light_default=float(data["stray_light_default"]),
            grid_nm=np.array(data["grid_nm"], dtype=np.float64),
            led_weights=np.array(data["led_weights"], dtype=np.float64),
            ext_hbo2=np.array(data["ext_hbo2"], dtype=np.float64),
            ext_hb=np.array(data["ext_hb"], dtype=np.float64),
            ext_br=np.array(data["ext_br"], dtype=np.float64),
            ext_hb_phantom=np.array(data["ext_hb_phantom"], dtype=np.float64),
            mua_water=np.array(data["mua_water"], dtype=np.float64),
            gamma_path_cm=float(gamma[0]),
            gamma_kappa=float(gamma[1]),
            gamma_q=float(gamma[2]),
            mc_log_mua=np.array(data["mc_log_mua"], dtype=np.float64),
            mc_mua_env=np.array(data["mc_mua_env"], dtype=np.float64),
            mc_od_table=np.array(data["mc_od_table"], dtype=np.float64),
            mc_path_table=np.array(data["mc_path_table"], dtype=np.float64),
            skin_feat_mean=np.array(data["skin_feat_mean"], dtype=np.float64),
            skin_feat_std=np.array(data["skin_feat_std"], dtype=np.float64),
            skin_rbf_centers=np.array(data["skin_rbf_centers"], dtype=np.float64),
            skin_rbf_gammas=np.array(data["skin_rbf_gammas"], dtype=np.float64),
            skin_rbf_w=np.array(data["skin_rbf_W"], dtype=np.float64),
            skin_rbf_b=np.array(data["skin_rbf_b"], dtype=np.float64),
            skin_ood_mean=np.array(data["skin_ood_mean"], dtype=np.float64),
            skin_ood_inv_cov=np.array(data["skin_ood_inv_cov"], dtype=np.float64),
            skin_ood_threshold=float(data["skin_ood_threshold"]),
            anchors_raw=_pair(data["anchors_raw"]),
            anchors_jpeg=_pair(data["anchors_jpeg"]),
            thb_scale=_pair(data["thb_scale"]),
            br_scale=_pair(data["br_scale"]),
            source="; ".join(f"{k}: {v}" for k, v in source_dict.items()),
        )


def _pair(values: NDArray[Any]) -> tuple[float, float]:
    """Пара чисел из массива констант."""
    first, second = (float(v) for v in values)
    return first, second


#: Константы прибора и моделей, с которыми работает пакет.
DEVICE = load()
