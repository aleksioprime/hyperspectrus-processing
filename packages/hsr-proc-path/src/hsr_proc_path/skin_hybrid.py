"""Пайплайн 2: двухслойный нелинейный RBF-декодер для кожи без бланка.

Почему для билирубина на живой коже нужен отдельный пайплайн. В коже нет
свободного от хромофоров бланка той же среды, а эпидермальный меланин и
каротин сильно перекрываются с билирубином на 450 и 517 нм: бланк-модели
(закон Бугера, гамма-путь и однородный Монте-Карло) там не сходятся. При этом
обычная линейная регрессия на восьми полосах занижает высокие концентрации и
неустойчиво экстраполирует за пределы обучающей выборки.

Цепочка расчёта по восьми полосам 450-939 нм (только numpy):

1. из оптической плотности каждого пикселя вычитается её среднее по полосам
   (``OD_norm``) - это снимает неизвестный множитель усиления белого эталона и
   равномерное ослабление света;
2. нормированный вектор подаётся в нелинейную регрессию на 256 радиальных
   базисных функциях (RBF Kernel Ridge), обученную на 2048 субъектах
   двухслойной белой модели Монте-Карло ``mcskin`` (неонатальная желтуха
   0-350 мкМ Br и перфузия взрослых 0,2-10% BVF с меланином, каротином и водой);
   RBF-ядро передаёт нелинейность пути в дерме и плавно затухает вне домена;
3. по ``OD_norm`` считается квадрат расстояния Махаланобиса до обучающего
   облака двойника, чтобы явно отметить пиксели вне домена (блики, не-кожа,
   межсессионный дрейф).

Единицы: дермальный билирубин и тканевый гемоглобин - в мкМ; сатурация -
доля от 0 до 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .calibration import DevicePathCalibration

Array = NDArray[Any]

#: Все восемь светодиодных полос прибора, на которых обучен двухслойный декодер.
ALL_BANDS_NM = (450, 517, 671, 775, 803, 851, 888, 939)


@dataclass(frozen=True)
class SkinHybridFit:
    """Результат двухслойного RBF-расчёта по N пикселям кожи."""

    bilirubin_um: Array
    """Дермальный билирубин в мкМ, (N,)."""

    hbo2_um: Array
    """Тканевый оксигемоглобин (THb · StO2) в мкМ, (N,)."""

    hb_um: Array
    """Тканевый дезоксигемоглобин (THb · (1 − StO2)) в мкМ, (N,)."""

    thb_um: Array
    """Полный тканевый гемоглобин в мкМ, (N,)."""

    sto2_twin: Array
    """Оценка сатурации двойника от 0 до 1, (N,)."""

    ood_mask: Array
    """Признак выхода пикселя за домен обучающего двойника по Махаланобису, (N,)."""

    mahalanobis_d2: Array
    """Квадрат расстояния Махаланобиса до облака двойника кожи, (N,)."""


def solve_skin_hybrid(
    od_all: Array,
    device: DevicePathCalibration,
    *,
    chunk_size: int = 16384,
) -> SkinHybridFit:
    """Восстановить дермальный Br, THb, HbO2, Hb и StO2 по 8-полосному OD (N, 8).

    Расчёт идёт чанками ``chunk_size``, чтобы матрица квадратов расстояний
    (чанк, 256) не занимала лишнюю память на кадрах 1280x720.
    """
    od = np.asarray(od_all, dtype=np.float64)
    n_samples = od.shape[0]
    od_norm = od - np.mean(od, axis=1, keepdims=True)
    z_all = (od_norm - device.skin_feat_mean[None, :]) / device.skin_feat_std[None, :]

    centers = device.skin_rbf_centers
    c_norm2 = np.sum(centers * centers, axis=1)
    gammas = device.skin_rbf_gammas
    weights = device.skin_rbf_w
    bias = device.skin_rbf_b

    pred = np.empty((n_samples, 3), dtype=np.float64)
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        zc = z_all[start:stop]
        z_norm2 = np.sum(zc * zc, axis=1, keepdims=True)
        # ||z − c||² = ||z||² + ||c||² − 2 z c^T считается одним матричным
        # умножением вместо создания промежуточного трёхмерного массива.
        dist2 = np.maximum(z_norm2 + c_norm2[None, :] - 2.0 * (zc @ centers.T), 0.0)
        for target in range(3):
            inv_2g2 = 1.0 / (2.0 * float(gammas[target]) ** 2)
            phi = np.exp(-dist2 * inv_2g2)
            pred[start:stop, target] = phi @ weights[:, target] + bias[target]

    br_um = np.clip(pred[:, 0], 0.0, 500.0)
    thb_um = np.exp(np.clip(pred[:, 1], np.log(1.0), np.log(1000.0)))
    sto2_twin = np.clip(pred[:, 2], 0.0, 1.0)
    hbo2_um = thb_um * sto2_twin
    hb_um = thb_um * (1.0 - sto2_twin)

    diff = od_norm - device.skin_ood_mean[None, :]
    d2 = np.einsum("ni,ij,nj->n", diff, device.skin_ood_inv_cov, diff)
    ood = d2 > device.skin_ood_threshold

    return SkinHybridFit(
        bilirubin_um=br_um,
        hbo2_um=hbo2_um,
        hb_um=hb_um,
        thb_um=thb_um,
        sto2_twin=sto2_twin,
        ood_mask=ood,
        mahalanobis_d2=d2,
    )
