"""Тесты расчёта с переменным оптическим путём и двухслойной модели кожи.

Пайплайн 1 проверяется обратимостью: по известным концентрациям строится
отражение через ту же прямую модель (``GammaPath`` с настоящей неравномерной
подсветкой прибора или ``MCPath`` с бланком среды), и расчёт обязан вернуть
исходные концентрации и ровную по кадру оксигенацию. Пайплайн 2 проверяется
на корректность карт ``Br``, ``HbO2``, ``Hb`` и индекса оксигенации; отдельно
проверяются бюджет времени на полном кадре RAW и прогон по снимкам окклюзии.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hsr_proc import registry
from hsr_proc.errors import InvalidInput
from hsr_proc.loading import discover_raw_frames, load_raw_cube
from hsr_proc.models import (
    Chromophore,
    OverlapMatrix,
    ProcessingParams,
    ProcessingRequest,
    ProcessingResult,
    SpectralCube,
)
from hsr_proc_path import PathProcessor
from hsr_proc_path.calibration import DEVICE
from hsr_proc_path.path_inversion import GammaPath, MCPath, SpectralDesign
from hsr_proc_path.preprocessing import evaluate_polynomial

SHAPE = (72, 128)
BANDS = DEVICE.wavelengths_nm


def _overlap_hb() -> OverlapMatrix:
    """Справочник прибора на восемь полос для HbO2 и Hb."""
    vals = np.array(
        [
            [62816.0, 103292.0],
            [26630.0, 32780.0],
            [291.0, 2795.0],
            [690.0, 1190.0],
            [830.0, 758.0],
            [1058.0, 693.0],
            [1128.0, 735.0],
            [1214.0, 693.0],
        ],
        dtype=np.float32,
    )
    return OverlapMatrix(BANDS, (Chromophore("HbO2"), Chromophore("Hb")), vals)


def _overlap_hb_br() -> OverlapMatrix:
    """Справочник прибора на восемь полос для HbO2, Hb и билирубина."""
    hb = _overlap_hb().values
    br = np.array([47200.0, 1520.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)[:, None]
    return OverlapMatrix(
        BANDS,
        (Chromophore("HbO2"), Chromophore("Hb"), Chromophore("Br")),
        np.hstack([hb, br]),
    )


def _make_gamma_cube(
    hbo2_um: float,
    hb_um: float,
    *,
    gain: float = 1.0,
    shape: tuple[int, int] = SHAPE,
) -> SpectralCube:
    """Линейный куб RAW по модели Gamma-path с неравномерной подсветкой прибора.

    Отражение вычисляется по прямой модели ``GammaPath`` с интегрированием по
    спектрам светодиодов и умножается на белый эталон прибора. ``gain`` задаёт
    равномерное ослабление яркости всего кадра.
    """
    gamma = GammaPath.from_constants(
        DEVICE.grid_nm,
        DEVICE.gamma_path_cm,
        DEVICE.gamma_kappa,
        DEVICE.gamma_q,
        mua_blank=DEVICE.mua_water,
    )
    ext = np.column_stack([DEVICE.ext_hbo2, DEVICE.ext_hb])
    design = SpectralDesign(led_weights=DEVICE.led_weights, extinction=ext)
    od, _ = design.evaluate(np.array([[hbo2_um, hb_um]]), gamma)
    refl = (10.0 ** (-od[0])) * gain
    white = evaluate_polynomial(DEVICE.flat_field, shape[0], shape[1], DEVICE.degree)
    data = np.clip(white * refl[:, None, None], 0.0, 1.0).astype(np.float32)
    return SpectralCube(BANDS, data, linear=True)


def _make_mc_phantom_cube(
    hb_um: float,
    br_um: float,
    *,
    gain: float = 1.0,
    shape: tuple[int, int] = SHAPE,
) -> tuple[SpectralCube, np.ndarray]:
    """Линейный куб однородного фантома по таблице Монте-Карло и его бланк."""
    mc = MCPath(
        log_mua=DEVICE.mc_log_mua,
        mua_env=DEVICE.mc_mua_env,
        od_table=DEVICE.mc_od_table,
        path_table=DEVICE.mc_path_table,
    )
    ext = np.column_stack([DEVICE.ext_hb_phantom, DEVICE.ext_br])
    design = SpectralDesign(led_weights=DEVICE.led_weights, extinction=ext)
    od, _ = design.evaluate(np.array([[hb_um, br_um]]), mc)
    blank = np.full(len(BANDS), 0.65, dtype=np.float64)
    refl = (10.0 ** (-od[0])) * blank * gain
    data = np.broadcast_to(refl[:, None, None], (len(BANDS), shape[0], shape[1])).astype(np.float32)
    return SpectralCube(BANDS, data.copy(), linear=True), blank


def _run(cube: SpectralCube, overlap: OverlapMatrix, **extra: Any) -> ProcessingResult:
    """Обработать куб с дополнительными параметрами."""
    params = ProcessingParams(extra=extra)
    return PathProcessor().process(ProcessingRequest(cube=cube, overlap=overlap, params=params))


def test_точка_входа_регистрируется() -> None:
    """Рабочее место находит расчёт ``path`` по имени из точки входа."""
    registry.refresh()
    assert registry.get_processor("path").name == "path"


def test_пайплайн_1a_восстанавливает_gamma_path_сквозь_подсветку() -> None:
    """HbO2 и Hb возвращаются точно, хотя кадр освещён неравномерно."""
    cube = _make_gamma_cube(110.0, 45.0)
    res = _run(cube, _overlap_hb(), decimate=1, smoothing=0.0)

    assert np.allclose(res.concentration("HbO2"), 110.0, rtol=0.02)
    assert np.allclose(res.concentration("Hb"), 45.0, rtol=0.03)
    assert np.allclose(res.thb_map, 155.0, rtol=0.02)
    assert res.oxygenation is not None
    assert float(np.ptp(res.oxygenation)) < 0.05


def test_пайплайн_1a_инвариантен_к_равномерному_затемнению() -> None:
    """Равномерное ослабление света уходит в свободный сдвиг и не меняет оксигенацию."""
    bright = _run(_make_gamma_cube(110.0, 45.0, gain=1.0), _overlap_hb())
    dim = _run(_make_gamma_cube(110.0, 45.0, gain=0.75), _overlap_hb())

    assert bright.oxygenation is not None and dim.oxygenation is not None
    assert np.allclose(bright.oxygenation, dim.oxygenation, atol=0.05)
    assert np.allclose(bright.thb_map, dim.thb_map, rtol=0.01)


def test_пайплайн_1b_mc_path_восстанавливает_высокие_hb_и_br() -> None:
    """MC-path восстанавливает высокие концентрации Hb (250 мкМ) и Br (130 мкМ)."""
    cube, blank = _make_mc_phantom_cube(250.0, 130.0, gain=0.92)
    overlap = OverlapMatrix(
        BANDS,
        (Chromophore("Hb"), Chromophore("Br")),
        _overlap_hb_br().values[:, [1, 2]],
    )
    res = _run(cube, overlap, blank_reflectance=blank, smoothing=0.0, decimate=1)

    assert "MC-path" in res.notes
    assert np.allclose(res.concentration("Hb"), 250.0, rtol=0.02)
    assert np.allclose(res.concentration("Br"), 130.0, rtol=0.02)


def test_пайплайн_2_skin_hybrid_возвращает_br_hb_и_оксигенацию() -> None:
    """Двухслойный декодер строит конечные неотрицательные карты Br, Hb и оксигенацию."""
    cube = _make_gamma_cube(90.0, 35.0)
    res = _run(cube, _overlap_hb_br())

    assert "Skin-Twin RBF" in res.notes
    assert set(res.concentrations) == {"HbO2", "Hb", "Br"}
    assert res.oxygenation is not None
    assert np.all(np.isfinite(res.concentration("Br")))
    assert np.all(res.concentration("Br") >= 0.0)


def test_неверный_режим_отклоняется() -> None:
    """Ошибка в имени режима должна дойти до пользователя через ``InvalidInput``."""
    with pytest.raises(InvalidInput):
        _run(_make_gamma_cube(90.0, 35.0), _overlap_hb(), mode="unknown_mode")


def test_кадр_raw_укладывается_в_бюджет() -> None:
    """Кадр RAW прибора (768x432) считается быстрее 10 с."""
    cube = _make_gamma_cube(100.0, 40.0, shape=(432, 768))
    started = time.perf_counter()
    res = _run(cube, _overlap_hb())
    elapsed = time.perf_counter() - started

    assert res.oxygenation is not None
    assert elapsed < 10.0


#: Кадры пробы с окклюзией 30.09.2026 из репозитория multispec. В этот
#: репозиторий снимки не попадают; тест пропускается, если их нет рядом.
OCCLUSION_FRAMES = Path(
    os.environ.get(
        "HSR_OCCLUSION_FRAMES",
        str(Path(__file__).resolve().parents[4] / "data/occlusion_20260930/frames"),
    )
)


@pytest.mark.skipif(not OCCLUSION_FRAMES.is_dir(), reason="кадров пробы с окклюзией рядом нет")
def test_проба_с_окклюзией_30_09_по_raw() -> None:
    """Настоящие снимки: оксигенация в центре падает при окклюзии и возвращается."""
    centre = {}
    for folder in sorted(OCCLUSION_FRAMES.iterdir()):
        res = _run(load_raw_cube(discover_raw_frames(folder)), _overlap_hb())
        means = res.metrics.centre
        assert means is not None and means.oxygenation is not None
        centre[folder.name.split("_", 1)[1]] = means.oxygenation

    before, after = centre["до_окклюзии"], centre["2_мин_после_окклюзии"]
    one, three = centre["1_мин_окклюзии"], centre["3_мин_окклюзии"]
    assert before > one > three, centre
    assert after > one, centre
