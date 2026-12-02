"""
Online Retail 전처리 코드
- 원본 Excel 파일을 읽어 K-means, Apriori, Content-based Filtering용 데이터를 생성합니다.
- 알고리즘 자체는 구현하지 않고, 각 알고리즘에 투입할 데이터만 준비합니다.

실행:
    pip install pandas openpyxl numpy
    python data_preprocessing.py --input "data/Online Retail.xlsx" --output-dir "data/processed"

생성 파일:
    clean_sales.csv             : 유효한 판매 거래
    customer_features.csv       : K-means용 고객별 특성
    transactions.csv            : Apriori용 주문별 상품 목록
    item_catalog.csv            : Content-based용 상품 설명 목록
    customer_item_purchases.csv : 고객-상품 구매 이력
    preprocessing_report.csv    : 전처리 단계별 행 수
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


def load_raw_data(input_path: Path) -> pd.DataFrame:
    """Excel 파일을 읽고 컬럼 및 자료형을 정리합니다."""
    if not input_path.exists():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {input_path}")

    df = pd.read_excel(input_path, engine="openpyxl")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"필수 컬럼이 없습니다: {missing_columns}")

    # 문자열 컬럼의 앞뒤 공백 및 자료형 통일
    for col in ["InvoiceNo", "StockCode", "Description", "Country"]:
        df[col] = df[col].astype("string").str.strip()

    # CustomerID는 결측치를 보존하면서 문자열로 변환
    df["CustomerID"] = df["CustomerID"].astype("string").str.strip()
    df["CustomerID"] = df["CustomerID"].replace("", pd.NA)

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    return df


def preprocess_data(raw_df: pd.DataFrame):
    """
    중복/취소/반품/비정상 가격 등을 처리하고,
    알고리즘별 데이터프레임을 생성합니다.
    """
    report = []

    def record(stage: str, data: pd.DataFrame):
        report.append({
            "stage": stage,
            "rows": len(data),
            "unique_invoices": data["InvoiceNo"].nunique()
                if "InvoiceNo" in data.columns else np.nan,
            "unique_customers": data["CustomerID"].nunique()
                if "CustomerID" in data.columns else np.nan,
            "unique_products": data["StockCode"].nunique()
                if "StockCode" in data.columns else np.nan,
        })

    df = raw_df.copy()
    record("원본 데이터", df)

    # 1) 완전히 동일한 중복 행 제거
    df = df.drop_duplicates().copy()
    record("중복 행 제거 후", df)

    # 2) 분석에 꼭 필요한 값이 없는 행 제거
    # CustomerID는 Apriori 분석에는 필수가 아니므로 여기서는 제외하지 않습니다.
    df = df.dropna(
        subset=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"]
    ).copy()
    record("핵심 거래 정보 결측 행 제거 후", df)

    # 3) 취소 주문 제거: InvoiceNo가 C로 시작하는 주문
    is_cancelled = df["InvoiceNo"].str.upper().str.startswith("C", na=False)
    df = df.loc[~is_cancelled].copy()
    record("취소 주문 제거 후", df)

    # 4) 반품/음수 수량 및 0 수량 제거
    df = df.loc[df["Quantity"] > 0].copy()
    record("양수 수량 거래만 유지한 후", df)

    # 5) 가격이 0 이하인 거래 제거
    df = df.loc[df["UnitPrice"] > 0].copy()
    record("양수 단가 거래만 유지한 후", df)

    # 6) 상품 코드/주문번호가 빈 문자열인 행 제거
    df = df.loc[
        df["InvoiceNo"].notna()
        & df["StockCode"].notna()
        & (df["InvoiceNo"].str.len() > 0)
        & (df["StockCode"].str.len() > 0)
    ].copy()

    # 상품 설명 결측은 알고리즘별로 다르게 처리합니다.
    # K-means/Apriori에는 Description이 필수가 아니므로 거래 데이터에는 남깁니다.
    df["Description"] = df["Description"].replace("", pd.NA)

    # 구매 금액 계산
    df["LineTotal"] = df["Quantity"] * df["UnitPrice"]

    # 정렬 및 인덱스 초기화
    clean_sales = df.sort_values(["InvoiceDate", "InvoiceNo"]).reset_index(drop=True)
    record("최종 유효 판매 거래", clean_sales)

    # ---------------------------------------------------------
    # A. K-means: 고객별 특성 데이터
    # ---------------------------------------------------------
    customer_sales = clean_sales.dropna(subset=["CustomerID"]).copy()

    reference_date = clean_sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    customer_features = (
        customer_sales.groupby("CustomerID")
        .agg(
            LastPurchaseDate=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("LineTotal", "sum"),
            TotalQuantity=("Quantity", "sum"),
            AverageQuantity=("Quantity", "mean"),
            UniqueProducts=("StockCode", "nunique"),
        )
        .reset_index()
    )

    customer_features["Recency"] = (
        reference_date - customer_features["LastPurchaseDate"].dt.normalize()
    ).dt.days

    # K-means 입력에 바로 사용할 숫자형 특성
    feature_columns = [
        "Recency",
        "Frequency",
        "Monetary",
        "TotalQuantity",
        "AverageQuantity",
        "UniqueProducts",
    ]

    # 로그 변환은 구매액/빈도처럼 치우친 값의 영향을 줄이기 위한 선택적 처리입니다.
    # 원본 해석을 위해 원래 값은 유지하고, 별도의 log 특성도 제공합니다.
    for col in ["Frequency", "Monetary", "TotalQuantity", "UniqueProducts"]:
        customer_features[f"Log_{col}"] = np.log1p(
            customer_features[col].clip(lower=0)
        )

    # 스케일링은 K-means 거리 계산을 위한 전처리입니다.
    # 표준화 값은 별도 컬럼으로 생성하여 원래 단위도 보존합니다.
    scale_columns = [
        "Recency",
        "Log_Frequency",
        "Log_Monetary",
        "Log_TotalQuantity",
        "AverageQuantity",
        "Log_UniqueProducts",
    ]

    for col in scale_columns:
        mean = customer_features[col].mean()
        std = customer_features[col].std(ddof=0)
        if pd.isna(std) or std == 0:
            customer_features[f"Scaled_{col}"] = 0.0
        else:
            customer_features[f"Scaled_{col}"] = (
                customer_features[col] - mean
            ) / std

    # ---------------------------------------------------------
    # B. Apriori: 주문번호별 상품 바구니
    # ---------------------------------------------------------
    # 한 주문 안에서 같은 상품이 여러 줄에 나타나더라도 한 번만 포함합니다.
    transaction_rows = (
        clean_sales[["InvoiceNo", "StockCode"]]
        .drop_duplicates()
        .sort_values(["InvoiceNo", "StockCode"])
    )

    transactions = (
        transaction_rows.groupby("InvoiceNo")["StockCode"]
        .apply(list)
        .reset_index(name="Items")
    )
    transactions["BasketSize"] = transactions["Items"].apply(len)

    # ---------------------------------------------------------
    # C. Content-based Filtering: 상품 설명 및 고객 구매 이력
    # ---------------------------------------------------------
    description_data = clean_sales.dropna(subset=["Description"]).copy()

    # StockCode마다 가장 자주 등장한 설명을 대표 설명으로 사용합니다.
    item_catalog = (
        description_data.groupby(["StockCode", "Description"])
        .size()
        .reset_index(name="DescriptionCount")
        .sort_values(
            ["StockCode", "DescriptionCount", "Description"],
            ascending=[True, False, True],
        )
        .drop_duplicates(subset=["StockCode"], keep="first")
        [["StockCode", "Description"]]
        .reset_index(drop=True)
    )

    customer_item_purchases = (
        customer_sales.groupby(["CustomerID", "StockCode"])
        .agg(
            PurchaseQuantity=("Quantity", "sum"),
            PurchaseAmount=("LineTotal", "sum"),
            PurchaseCount=("InvoiceNo", "nunique"),
        )
        .reset_index()
    )

    # 보고서용 처리 결과
    report_df = pd.DataFrame(report)

    # 알고리즘별 추가 요약 정보
    summary_rows = [
        {
            "stage": "K-means 고객 데이터",
            "rows": len(customer_features),
            "unique_invoices": customer_sales["InvoiceNo"].nunique(),
            "unique_customers": customer_features["CustomerID"].nunique(),
            "unique_products": customer_sales["StockCode"].nunique(),
        },
        {
            "stage": "Apriori 주문 바구니",
            "rows": len(transactions),
            "unique_invoices": transactions["InvoiceNo"].nunique(),
            "unique_customers": np.nan,
            "unique_products": transaction_rows["StockCode"].nunique(),
        },
        {
            "stage": "Content-based 상품 목록",
            "rows": len(item_catalog),
            "unique_invoices": np.nan,
            "unique_customers": np.nan,
            "unique_products": item_catalog["StockCode"].nunique(),
        },
    ]
    report_df = pd.concat(
        [report_df, pd.DataFrame(summary_rows)], ignore_index=True
    )

    return (
        clean_sales,
        customer_features,
        transactions,
        item_catalog,
        customer_item_purchases,
        report_df,
        feature_columns,
        scale_columns,
    )


def save_outputs(
    output_dir: Path,
    clean_sales: pd.DataFrame,
    customer_features: pd.DataFrame,
    transactions: pd.DataFrame,
    item_catalog: pd.DataFrame,
    customer_item_purchases: pd.DataFrame,
    report_df: pd.DataFrame,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_sales.to_csv(output_dir / "clean_sales.csv", index=False, encoding="utf-8-sig")
    customer_features.to_csv(
        output_dir / "customer_features.csv", index=False, encoding="utf-8-sig"
    )

    # 리스트 형태의 Items 컬럼은 CSV에서 문자열로 저장됩니다.
    # 추후 읽을 때 ast.literal_eval()로 리스트로 복원할 수 있습니다.
    transactions.to_csv(
        output_dir / "transactions.csv", index=False, encoding="utf-8-sig"
    )
    item_catalog.to_csv(
        output_dir / "item_catalog.csv", index=False, encoding="utf-8-sig"
    )
    customer_item_purchases.to_csv(
        output_dir / "customer_item_purchases.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report_df.to_csv(
        output_dir / "preprocessing_report.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main():
    parser = argparse.ArgumentParser(description="Online Retail 전처리")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/Online Retail.xlsx"),
        help="원본 Online Retail.xlsx 경로",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="전처리 결과 저장 폴더",
    )
    args = parser.parse_args()

    raw_df = load_raw_data(args.input)

    (
        clean_sales,
        customer_features,
        transactions,
        item_catalog,
        customer_item_purchases,
        report_df,
        feature_columns,
        scale_columns,
    ) = preprocess_data(raw_df)

    save_outputs(
        args.output_dir,
        clean_sales,
        customer_features,
        transactions,
        item_catalog,
        customer_item_purchases,
        report_df,
    )

    print("\n===== 전처리 완료 =====")
    print(f"원본 데이터 행 수: {len(raw_df):,}")
    print(f"유효 판매 거래 행 수: {len(clean_sales):,}")
    print(f"K-means 고객 수: {len(customer_features):,}")
    print(f"Apriori 주문 바구니 수: {len(transactions):,}")
    print(f"상품 목록 수: {len(item_catalog):,}")
    print(f"고객-상품 구매 조합 수: {len(customer_item_purchases):,}")

    print("\n===== K-means 입력 컬럼 =====")
    print(scale_columns)

    print("\n===== 단계별 처리 결과 =====")
    print(report_df.to_string(index=False))

    print(f"\n저장 위치: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
