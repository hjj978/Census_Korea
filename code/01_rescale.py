# -*- coding: utf-8 -*-
"""
donor 설문을 인구주택총조사 기준으로 리스케일링해서 원자료에 열로 붙인다.

  recipient : 인구주택총조사 2020          ← 기준. 건드리지 않는다.
  donor     : 가구에너지패널 2020          → y: 에어컨 연간 전력량
              가계동향조사 2021            → y: 주거수도광열비

두 donor의 설문 문항 중 총조사에도 같은 질문이 있는 것만 골라, 총조사의 코드값에
맞춰 변환한 뒤 `<총조사 변수명>_rc` 라는 이름으로 원자료 뒤에 붙인다(rc = recoded).
원본 열은 이름·순서·값을 그대로 둔다.

실행:  python rescale.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────
# 경로 설정 — 필요하면 여기만 고치면 된다
# ─────────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
RAW = next(d for d in (HERE / "raw_data", HERE.parent / "raw_data", HERE)
           if d.is_dir() and any(d.glob("*.csv")))
OUT = RAW.parent / "clean_data"

# 파일명에 이 말이 들어 있으면 그 자료로 인식한다
PATTERNS = {"census": "인구주택총조사", "hies": "가계동향",
            "hhd": "주택및가구특성", "app": "가전기기"}

HEPS_MISSING = [-7, -8, -9]   # HEPS 전 변수 공통 결측코드 (해당없음/모름/거절)
BASE_YEAR = 2020              # 총조사 기준연도. 건축연도 환산에 쓴다

# ─────────────────────────────────────────────────────────────────────────
# 변환표 — 왼쪽이 donor 원본 코드, 오른쪽이 총조사 코드
# ─────────────────────────────────────────────────────────────────────────

# 거처종류코드 (총조사: 1단독 2아파트 3연립 4다세대 5비거주용 6오피스텔
#                      7숙박업소객실 8기숙사·사회시설 9판잣집 10기타)
# HEPS r2_s11_101: 1일반단독 2다가구단독 3영업겸용단독 4연립 5다세대 6아파트
#                  7비거주용건물내 8오피스텔 9고시원·고시텔 10기타
#   → 단독 3종이 총조사 1로 합쳐진다(세부 구분은 단독주택종류코드_rc 로 따로 보존)
#   → 고시원(9)은 총조사에 대응 범주가 없어 10(기타)으로 보낸다
HOUSE_HEPS = {1: 1, 2: 1, 3: 1, 4: 3, 5: 4, 6: 2, 7: 5, 8: 6, 9: 10, 10: 10}

# 가계동향 거처구분코드: 1단독(다가구포함) 2아파트 3연립 4다세대 5비거주용 6오피스텔 7기타
#   → 1~6이 총조사와 순서까지 그대로 맞는다. 7만 10으로 보낸다
HOUSE_HIES = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 10}

# 단독주택종류코드 (총조사: 1일반 2다가구 3영업겸용) — HEPS만 복원 가능
#   가계동향은 단독주택을 하나로만 조사해서 만들 수 없다
DETACHED_HEPS = {1: 1, 2: 2, 3: 3}

# 점유형태코드 (총조사: 1자기집 2전세 3보증부월세 4무보증월세 5사글세 6무상)
# HEPS g_s11_111: 1자가 2전세 3월세 4기타
#   → HEPS는 월세를 한 범주로만 조사해 총조사 3·4·5를 구분할 수 없다.
#     가장 흔한 3(보증금 있는 월세)으로 보낸다
TENURE_HEPS = {1: 1, 2: 2, 3: 3, 4: 6}

# 가계동향 입주형태코드: 1자기집 2무상주택 3사택 4전세 5영구임대 6보증부월세 7보증금없는월세
#   → 보증부/무보증을 나눠 조사하므로 총조사 3·4로 정확히 간다
#     5(영구임대)는 보증금+월세 구조라 3으로, 2·3은 6(무상)으로 묶는다
TENURE_HIES = {1: 1, 4: 2, 6: 3, 7: 4, 5: 3, 2: 6, 3: 6}

# 난방 — 총조사는 난방시설코드(1중앙 2지역 3개별)와 개별난방종류코드(1~7)로 나뉜다
# HEPS r8_s11_201_300(주난방설비 22범주)에서 두 열을 모두 만든다
FACILITY_HEPS = {1: 2, 2: 1, **{k: 3 for k in range(3, 23)}}   # 1지역 2중앙 나머지 개별
# 개별난방종류코드 (총조사: 1도시가스 2기름 3LPG 4전기 5연탄 6화목 7기타)
#   중앙·지역난방(1,2)은 연료 정보가 없으므로 비워 둔다
FUEL_HEPS = {3: 2, 4: 3, 5: 1, 6: 4, 7: 5, 8: 5, 9: 6, 10: 6, 11: 6,
             12: 7, 13: 7, 14: 7, 15: 2, 16: 3, 17: 5, 18: 4, 19: 4, 20: 4,
             21: 4, 22: 7}

# 동읍면부구분코드 (총조사: 1읍부 2면부 3동부)
# 가계동향 도시읍면부구분코드: 0비도시 1도시
#   → 도시(1)만 동부(3)로 확정된다. 비도시는 읍·면 중 어느 쪽인지 알 수 없어 비워 둔다
URBAN_HIES = {1: 3}

# 주거용연면적코드 경계(㎡) — 총조사 구간을 그대로 쓴다 (1: 20이하 … 9: 230초과)
AREA_BINS = [0, 20, 40, 60, 85, 100, 130, 165, 230, np.inf]


# ─────────────────────────────────────────────────────────────────────────
# 변환 함수
# ─────────────────────────────────────────────────────────────────────────
def num(df, col):
    """숫자 Series를 돌려준다. 열이 없으면 전부 결측."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def clean_heps(df):
    """HEPS 결측코드(-7/-8/-9)를 결측으로 바꾼 사본. 원본은 건드리지 않는다."""
    out = df.copy()
    cols = out.select_dtypes("number").columns
    out[cols] = out[cols].mask(out[cols].isin(HEPS_MISSING))
    return out


def to_area_code(m2):
    """전용/연면적(㎡) → 총조사 주거용연면적코드 1~9."""
    v = pd.to_numeric(m2, errors="coerce")
    code = np.searchsorted(AREA_BINS[1:-1], v.to_numpy(float), side="left") + 1.0
    return pd.Series(code, index=v.index).mask(v.isna() | (v < 0))


def to_built_code(year):
    """준공연도(서기) → 총조사 건축연도코드.
    총조사는 2010~2020년을 단년(11~1)으로, 그 이전을 구간으로 준다."""
    y = pd.to_numeric(year, errors="coerce")
    out = pd.Series(np.nan, index=y.index)
    out = out.mask(y.between(2010, BASE_YEAR), (BASE_YEAR + 1) - y)
    out = out.mask(y.between(2005, 2009), 12)
    out = out.mask(y.between(2000, 2004), 13)
    out = out.mask(y.between(1990, 1999), 14)
    out = out.mask(y.between(1980, 1989), 15)
    out = out.mask(y.le(1979), 16)
    return out


def to_household_code(n_person):
    """가구원수 → 총조사 가구구분코드.
    1명이면 1(1인가구)로 확정된다. 2명 이상은 가족/비친족 구성을 알 수 없어 결측."""
    n = pd.to_numeric(n_person, errors="coerce")
    return pd.Series(np.where(n.eq(1), 1.0, np.nan), index=n.index)


# ─────────────────────────────────────────────────────────────────────────
# y 변수
# ─────────────────────────────────────────────────────────────────────────
def aircon_kwh(app):
    """에어컨 연간 전력량(kWh).

    HEPS에 전력량 측정값이 없어 기기 정보로 계산한다.
        Σ (정격소비전력 W × 연평균 사용일수 × 1일 평균 이용시간) ÷ 1000
    에어컨은 최대 5대까지 조사된다. 미보유 가구는 0(결측 아님)으로 둔다.
    """
    n = num(app, "s11_app3_numb")
    total = pd.Series(0.0, index=app.index)
    for i in range(1, 6):
        watt = num(app, f"s11_app3_{i}007_r")      # 정격(표준)소비전력 W
        days = num(app, f"s11_app3_{i}018_r")      # 연평균 사용 일수
        hours = num(app, f"s11_app3_{i}020_r")     # 1일 평균 이용시간
        total += (watt * days * hours / 1000).fillna(0)
    total[n.eq(0)] = 0.0                            # 미보유는 0
    total[n.gt(0) & total.eq(0)] = np.nan           # 보유인데 사용정보 없으면 결측
    return total


def aircon_grade(app):
    """에어컨 평균 효율등급(1~5). 코드 6(확인불가)은 평균에서 뺀다."""
    grades = []
    for i in range(1, 6):
        g = num(app, f"s11_app3_{i}009")
        grades.append(g.mask(g.eq(6)))
    return pd.concat(grades, axis=1).mean(axis=1)


# ─────────────────────────────────────────────────────────────────────────
# 입출력
# ─────────────────────────────────────────────────────────────────────────
def read(key):
    """원자료 한 개를 읽는다.
    float_precision='round_trip' 이라야 소수가 그대로 보존된다
    (pandas 기본 파서는 마지막 자리를 1 ULP 틀린다)."""
    path = next(f for f in sorted(RAW.glob("*.csv"))
                if PATTERNS[key] in f.name and not f.stem.endswith("_new"))
    for enc in ("cp949", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False,
                               float_precision="round_trip"), path
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"{path.name} 인코딩을 판별할 수 없습니다.")


def save(df, path):
    """원래 파일명 뒤에 _new 를 붙여 저장한다."""
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / (path.stem + "_new.csv")
    try:
        df.to_csv(target, index=False, encoding="cp949")
    except UnicodeEncodeError:
        df.to_csv(target, index=False, encoding="utf-8-sig")
    return target


def attach(raw, new_cols):
    """원본은 그대로 두고 새 열만 뒤에 붙인다."""
    add = pd.DataFrame({k: v.reset_index(drop=True) for k, v in new_cols.items()})
    return pd.concat([raw.reset_index(drop=True), add], axis=1)


# ─────────────────────────────────────────────────────────────────────────
def main():
    # ── 가구에너지패널 ────────────────────────────────────────────────
    hhd, hhd_path = read("hhd")       # 주택·가구특성 (가구당 1행)
    app, _ = read("app")              # 가전기기 (가구당 1행)
    h = clean_heps(hhd)               # 결측코드 정리본 — 변환에만 쓴다
    a = clean_heps(app)

    house = num(h, "r2_s11_101")      # 주택종류
    heat = num(h, "r8_s11_201_300")   # 주난방설비기기

    hhd_new = attach(hhd, {
        "행정구역시도코드_rc": num(h, "s11_city"),          # 11~39 체계가 총조사와 동일
        "거처종류코드_rc":     house.map(HOUSE_HEPS),
        "단독주택종류코드_rc":  house.map(DETACHED_HEPS),    # 단독주택 가구만 값이 생긴다
        "점유형태코드_rc":     num(h, "g_s11_111").map(TENURE_HEPS),
        "난방시설코드_rc":     heat.map(FACILITY_HEPS),
        "개별난방종류코드_rc":  heat.map(FUEL_HEPS),
        "주거용연면적코드_rc":  to_area_code(num(h, "m_r2_s11_106_10")),
        "건축연도코드_rc":     to_built_code(num(h, "m_r_s11_105")),
        "가구구분코드_rc":     to_household_code(num(h, "s11_801")),
        # y 및 보조 변수 — 가전기기 파일에서 계산해 가구 단위로 옮긴다
        "y_에어컨전력량_kWh":  aircon_kwh(a),
        "에어컨_보유대수":      num(a, "s11_app3_numb"),
        "에어컨_평균효율등급":   aircon_grade(a),
    })

    # ── 가계동향조사 ──────────────────────────────────────────────────
    hies, hies_path = read("hies")
    utility = num(hies, "가계지출_소비지출_주거수도광열비")   # 연간, 원

    hies_new = attach(hies, {
        "동읍면부구분코드_rc":  num(hies, "도시읍면부구분코드").map(URBAN_HIES),
        "거처종류코드_rc":     num(hies, "거처구분코드").map(HOUSE_HIES),
        "점유형태코드_rc":     num(hies, "입주형태코드").map(TENURE_HIES),
        "주거용연면적코드_rc":  to_area_code(num(hies, "주거용전용면적")),
        "가구구분코드_rc":     to_household_code(num(hies, "가구원수")),
        # y
        "y_주거수도광열비_원":   utility,
        "y_주거수도광열비_만원":  utility / 10_000,
    })

    print(save(hhd_new, hhd_path))
    print(save(hies_new, hies_path))


if __name__ == "__main__":
    main()