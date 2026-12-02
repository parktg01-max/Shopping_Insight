# Shopping Insight

https://shoppinginsight-8kskay4jhkxdsgtqb5njrr.streamlit.app/

## 프로젝트 소개

데이터마이닝 기반 온라인 쇼핑몰 고객 분석 및
개인 맞춤형 상품 추천 시스템입니다.

## 데이터셋

- UCI Online Retail Dataset
- 원본 거래 데이터: 541,909행
- 데이터 출처:
  https://archive.ics.uci.edu/dataset/352/online+retail

## 주요 데이터마이닝 알고리즘

### 1. K-means Clustering
- RFM 기반 고객 세분화
- 유클리드 거리 기반 군집화
- SSE 및 Silhouette Score 평가

### 2. Apriori
- 빈발 상품 집합 탐색
- 연관 규칙 생성
- Support, Confidence, Lift 계산
- 장바구니 기반 상품 추천

### 3. Content-based Filtering
- 상품 설명 텍스트 전처리
- TF-IDF 직접 구현
- Cosine Similarity 계산
- 고객별 개인 맞춤형 상품 추천

## 개발 환경

- Python
- Google Colab
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Altair

## 실행 방법

프로젝트 폴더에서 다음 명령어를 실행합니다.

    python -m pip install -r requirements.txt

    python -m streamlit run app.py

브라우저 접속 주소:

    http://localhost:8501

## 주요 기능

1. 쇼핑몰 거래 통계 대시보드
2. 고객 구매 패턴 및 군집 분석
3. 상품 연관 규칙 분석
4. 개인 맞춤형 상품 추천
5. 알고리즘 성능 평가

## 구현 특징

K-means, Apriori, Content-based Filtering의
핵심 알고리즘을 직접 구현하였습니다.

완성된 데이터마이닝 알고리즘 라이브러리는
사용하지 않았습니다.
