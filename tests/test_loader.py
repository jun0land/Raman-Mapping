"""loader.py 파일 포맷 로딩 테스트 — 실제 샘플 파일 기반.

새 'labeled equipment' 포맷(라벨 열 + 라벨 파수축 행) 지원 및
기존 equipment 포맷 무회귀(regression) 검증.
"""

import io
from pathlib import Path

import numpy as np
import pytest

from core import loader

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"
NEW_CSV = SAMPLE_DIR / "another format.csv"
NEW_TXT = SAMPLE_DIR / "another format.txt"
LEGACY_CSV = SAMPLE_DIR / "sample raman mapping raw data.csv"


def test_new_format_csv():
    data = loader.load_file(str(NEW_CSV))
    assert data.source_format == "equipment"
    assert data.spectra.shape == (400, 1024)
    assert data.n_waves == 1024
    assert data.map_width == 20
    assert data.map_height == 20
    assert data.step_x == 1.5
    assert data.step_y == 1.5
    assert data.coords is not None
    assert data.coords.shape == (400, 2)
    # 파수 오름차순
    assert np.all(np.diff(data.waves) > 0)
    # 원본 첫 데이터 셀(파수축이 이미 오름차순이라 열 순서 보존)
    assert data.spectra[0, 0] == 807.0


def test_new_format_txt():
    data = loader.load_file(str(NEW_TXT))
    assert data.source_format == "equipment"
    assert data.spectra.shape == (400, 1024)
    assert data.n_waves == 1024
    assert data.map_width == 20
    assert data.map_height == 20
    assert data.step_x == 1.5
    assert data.step_y == 1.5
    assert data.coords is not None
    assert data.coords.shape == (400, 2)
    assert np.all(np.diff(data.waves) > 0)
    assert data.spectra[0, 0] == 807.0


def test_new_format_csv_txt_equivalent():
    csv_data = loader.load_file(str(NEW_CSV))
    txt_data = loader.load_file(str(NEW_TXT))
    assert np.allclose(csv_data.waves, txt_data.waves)
    assert np.allclose(csv_data.spectra, txt_data.spectra)


def test_legacy_equipment_regression():
    data = loader.load_file(str(LEGACY_CSV))
    assert data.source_format == "equipment"
    assert data.spectra.shape == (400, 1024)


def test_validate_grid_exact_and_leftover():
    # 정확히 일치 → OK
    loader.validate_grid(400, 20, 20)
    # 그리드가 포인트보다 작음(초과 포인트는 호출부에서 잘라 씀) → OK
    loader.validate_grid(400, 10, 10)   # 100 <= 400
    loader.validate_grid(400, 19, 20)   # 380 <= 400


def test_validate_grid_rejects_oversized():
    # 그리드가 포인트 수보다 큼 → 값 부족이므로 에러
    with pytest.raises(ValueError):
        loader.validate_grid(100, 20, 20)   # 400 > 100


# ---------------------------------------------------------------------------
# 신버전 장비 소프트웨어 CSV (2026-12 확인): 'X Values' 축, '(x_y_z)' 라벨,
# Map Width/Height 없음, 'Step,X,1,Y,1,Z,0.2,' 축별 표기, 행 끝 콤마, BOM
# ---------------------------------------------------------------------------
def _new_software_csv(points, step="Step,X,1.5,Y,2,Z,0.2,"):
    head = ["Comment,", "", "Unit,Wavenumber", "Grating,1200gr_VIS", "",
            "Measuring Condition", "Exposure Time(s),1.00001", "Laser Power(%),40", "",
            "Scan Type,Point", "Region Size,X,3,Y,2,Z,20,", step, "",
            "X Values,-3.5,100,200.5,"]
    body = [f"({x}_{y}_{z}),{x},{y},{z}," for x, y, z in points]
    return ("\ufeff" + "\r\n".join(head + body) + "\r\n").encode("utf-8")


def _load_bytes(raw):
    return loader.load_file(io.BytesIO(raw), filename="Mapping.csv")


def test_new_software_labels_and_grid():
    pts = [(x, y, 0) for y in range(2) for x in range(3)]
    data = _load_bytes(_new_software_csv(pts))
    assert data.spectra.shape == (6, 3)
    assert data.waves.tolist() == [-3.5, 100, 200.5]
    assert (data.map_width, data.map_height) == (3, 2)
    assert (data.step_x, data.step_y) == (1.5, 2)
    assert data.metadata["step_z"] == "0.2"
    assert data.coords.tolist() == [[x, y] for x, y, _ in pts]


def test_new_software_reorders_points_by_layer_then_row():
    pts = [(x, y, z) for x in range(3) for y in range(2) for z in range(2)]
    data = _load_bytes(_new_software_csv(pts))
    expected = [[x, y, z] for z in range(2) for y in range(2) for x in range(3)]
    assert data.spectra.tolist() == expected
    assert (data.map_width, data.map_height) == (3, 2)


def test_new_software_incomplete_map_has_no_grid_hint():
    pts = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0)]
    data = _load_bytes(_new_software_csv(pts))
    assert data.n_points == 4
    assert data.map_width is None


def test_unknown_labels_raise_readable_error():
    raw = _new_software_csv([(0, 0, 0)]).replace(b"(0_0_0)", b"P1")
    with pytest.raises(ValueError, match="P1"):
        _load_bytes(raw)
