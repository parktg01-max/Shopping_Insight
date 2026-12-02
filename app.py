"""Shopping Insight | SCE331 Data Mining project.
Run: python -m streamlit run app.py
Data: /content or Google Drive Shopping_Insight/results (or ./results).
"""
import os
import time
import math
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(page_title='Shopping Insight', page_icon='🛍️', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1250px; padding-top: 2.2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.24); border-radius: 12px; padding: 14px 16px;}
[data-testid="stSidebar"] h1 {font-size: 1.35rem;}
</style>''', unsafe_allow_html=True)
BASE = Path(__file__).resolve().parent
ROOTS = [BASE, BASE / 'results', Path('/content'),
         Path('/content/drive/MyDrive/Shopping_Insight/results')]
if os.environ.get('SHOPPING_RESULTS'):
    ROOTS.insert(0, Path(os.environ['SHOPPING_RESULTS']))


def locate(name):
    for root in ROOTS:
        p = root / name
        if p.is_file():
            return p
    return None


@st.cache_data(show_spinner=False)
def read_csv(path, **kwargs):
    return pd.read_csv(path, **kwargs)


def table(name, required=True, **kwargs):
    path = locate(name)
    if path is None:
        if required:
            st.error(f'필요한 파일이 없습니다: {name}. Colab 저장 경로를 확인하세요.')
            st.stop()
        return None
    return read_csv(str(path), **kwargs)


@st.cache_data(show_spinner=False)
def load_sales(path):
    df = pd.read_csv(path, dtype={'StockCode': 'string', 'InvoiceNo': 'string'},
                     parse_dates=['InvoiceDate'])
    df['StockCode'] = df['StockCode'].str.strip().str.upper()
    if 'TotalPrice' not in df:
        df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    return df


def sales():
    p = locate('cleaned_online_retail.csv')
    if not p:
        st.error('cleaned_online_retail.csv 파일을 찾을 수 없습니다.')
        st.stop()
    return load_sales(str(p))


# 1. K-means: direct implementation

def kmeans(X, k=2, max_iters=100, tol=1e-4, random_state=42):
    rng = np.random.default_rng(random_state)
    centroids = X[rng.choice(len(X), k, replace=False)].copy()
    for iteration in range(max_iters):
        distances = np.sum((X[:, None] - centroids) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)
        new_centroids = np.zeros_like(centroids)
        for i in range(k):
            points = X[labels == i]
            new_centroids[i] = points.mean(axis=0) if len(points) else X[rng.integers(len(X))]
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break
    labels = np.argmin(np.sum((X[:, None] - centroids) ** 2, axis=2), axis=1)
    return labels, centroids, iteration + 1


@st.cache_data(show_spinner=False)
def cluster_customers(path, k):
    df = load_sales(path)
    ref = df['InvoiceDate'].max().normalize() + pd.Timedelta(days=1)
    rfm = df.dropna(subset=['CustomerID']).groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda x: (ref - x.max().normalize()).days),
        Frequency=('InvoiceNo', 'nunique'), Monetary=('TotalPrice', 'sum')).reset_index()
    rfm['CustomerID'] = rfm['CustomerID'].astype(int)
    X = np.log1p(rfm[['Recency', 'Frequency', 'Monetary']].to_numpy(float))
    std = X.std(axis=0)
    std[std == 0] = 1
    X = (X - X.mean(axis=0)) / std
    start = time.perf_counter()
    labels, centroids, iterations = kmeans(X, k)
    elapsed = time.perf_counter() - start
    sse = float(np.sum((X - centroids[labels]) ** 2))
    rfm['Cluster'] = labels
    summary = rfm.groupby('Cluster').agg(CustomerCount=('CustomerID', 'count'),
        AvgRecency=('Recency', 'mean'), AvgFrequency=('Frequency', 'mean'),
        AvgMonetary=('Monetary', 'mean')).round(2).reset_index()
    return rfm, summary, sse, iterations, elapsed


# 2. Apriori: level-wise candidate join and prune, vertical TID intersections

def apriori(transactions, min_support=0.01, max_len=3):
    n = len(transactions)
    if not n:
        return {}
    min_count = math.ceil(min_support * n)
    tidsets = defaultdict(set)
    for tid, items in enumerate(transactions):
        for item in set(items):
            tidsets[(item,)].add(tid)
    current = {s: ids for s, ids in tidsets.items() if len(ids) >= min_count}
    result = {s: len(ids) / n for s, ids in current.items()}
    for k in range(2, max_len + 1):
        if not current:
            break
        previous = sorted(current)
        previous_set = set(previous)
        next_level = {}
        for i, left in enumerate(previous):
            for right in previous[i+1:]:
                if left[:-1] != right[:-1]:
                    break
                candidate = left + (right[-1],)
                if not all(s in previous_set for s in combinations(candidate, k-1)):
                    continue
                ids = current[left] & current[right]
                if len(ids) >= min_count:
                    next_level[candidate] = ids
                    result[candidate] = len(ids) / n
        current = next_level
    return result


def generate_rules(itemsets, min_confidence=.3, min_lift=1.0):
    rows = []
    for items, support in itemsets.items():
        for size in range(1, len(items)):
            for a in combinations(items, size):
                b = tuple(sorted(set(items) - set(a)))
                confidence = support / itemsets[a]
                lift = confidence / itemsets[b]
                if confidence >= min_confidence and lift >= min_lift:
                    rows.append((a, b, support, confidence, lift))
    return pd.DataFrame(rows, columns=['Antecedent', 'Consequent', 'Support', 'Confidence', 'Lift']).sort_values(
        ['Lift', 'Confidence', 'Support'], ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def mining_input(path):
    df = load_sales(path)
    df = df[df['StockCode'].str.fullmatch(r'\d{5}[A-Z]*', na=False)]
    baskets = df.groupby('InvoiceNo')['StockCode'].apply(lambda x: sorted(set(x))).tolist()
    names = (df.dropna(subset=['Description']).groupby(['StockCode','Description']).size()
             .reset_index(name='Count').sort_values(['StockCode','Count','Description'], ascending=[True,False,True])
             .drop_duplicates('StockCode').set_index('StockCode')['Description'].to_dict())
    return baskets, names


@st.cache_data(show_spinner=False)
def mine_itemsets(path, support, max_len):
    transactions, _ = mining_input(path)
    start = time.perf_counter()
    itemsets = apriori(transactions, support, max_len)
    return itemsets, time.perf_counter() - start


def recommend_basket(items, rules, top_n=5):
    basket = set(items)
    scores = {}
    for row in rules.itertuples(index=False):
        if len(row.Consequent) != 1 or not set(row.Antecedent).issubset(basket):
            continue
        item = row.Consequent[0]
        if item in basket:
            continue
        score = (row.Lift, row.Confidence, row.Support)
        if item not in scores or score > scores[item]:
            scores[item] = score
    ranked = sorted(scores, key=lambda item: (-scores[item][0], -scores[item][1], -scores[item][2], item))[:top_n]
    return pd.DataFrame([(item, *scores[item]) for item in ranked], columns=['StockCode','Lift','Confidence','Support'])


# 3. Content-based Filtering: use manually built normalized TF-IDF matrix from Colab

@st.cache_resource(show_spinner=False)
def load_content(catalog_path, matrix_path, purchases_path):
    catalog = pd.read_csv(catalog_path, dtype={'StockCode': str})
    matrix = np.load(matrix_path, allow_pickle=False)
    if matrix.ndim != 2 or len(catalog) != matrix.shape[0] or not catalog['StockCode'].is_unique:
        raise ValueError('상품 목록과 TF-IDF 행렬의 크기 또는 상품 코드가 일치하지 않습니다.')
    if not np.isfinite(matrix).all():
        raise ValueError('TF-IDF 행렬에 비정상 값이 있습니다.')
    index = {code: i for i, code in enumerate(catalog['StockCode'])}
    history = (pd.read_csv(purchases_path, usecols=['CustomerID','StockCode'], dtype={'StockCode': str})
               .dropna(subset=['CustomerID']).groupby('CustomerID')['StockCode'].apply(lambda x: sorted(set(x))).to_dict())
    return catalog, matrix, index, history


def content_recommend(items, catalog, matrix, index, top_n=5):
    ids = [index[x] for x in sorted(set(items)) if x in index]
    if not ids:
        return pd.DataFrame(columns=['StockCode','Description','Similarity']), None
    profile = matrix[ids].mean(axis=0)
    norm = np.linalg.norm(profile)
    if norm == 0:
        return pd.DataFrame(columns=['StockCode','Description','Similarity']), None
    profile = profile / norm
    similarities = np.clip(matrix @ profile, 0, 1)
    similarities[ids] = -1
    ranked = np.argsort(-similarities, kind='stable')
    ranked = ranked[similarities[ranked] > 0][:top_n]
    result = catalog.iloc[ranked][['StockCode','Description']].copy()
    result['Similarity'] = similarities[ranked]
    return result.reset_index(drop=True), profile


def show_data(df):
    st.dataframe(df, use_container_width=True, hide_index=True)


st.sidebar.title('🛍️ Shopping Insight')
st.sidebar.caption('Online Retail · Data Mining')
page = st.sidebar.radio('메뉴', ['대시보드', '고객 세분화 (K-means)', '연관 상품 (Apriori)', '맞춤형 추천 (Content-based)', '성능 평가'])
st.sidebar.divider()
st.sidebar.caption('SCE331 · Data Mining Project')
st.sidebar.caption('핵심 알고리즘은 Python/NumPy로 직접 구현')

if page == '대시보드':
    st.title('Shopping Insight')
    st.caption('데이터마이닝 기반 온라인 쇼핑몰 고객 분석 및 상품 추천 시스템')
    df = sales()
    cols = st.columns(4)
    cols[0].metric('유효 거래 행', f'{len(df):,}')
    cols[1].metric('고객 수', f"{df['CustomerID'].nunique():,}")
    cols[2].metric('주문 수', f"{df['InvoiceNo'].nunique():,}")
    cols[3].metric('알고리즘', '3개')
    st.subheader('알고리즘별 기능')
    st.markdown('**K-means** · RFM 기반 고객 세분화  \n**Apriori** · 장바구니 기반 연관 상품 추천  \n**Content-based Filtering** · 상품 설명 기반 개인 맞춤형 추천')
    st.subheader('월별 유효 판매 금액 (£)')
    monthly = df.groupby(df['InvoiceDate'].dt.to_period('M'))['TotalPrice'].sum()
    monthly.index = monthly.index.astype(str)
    st.line_chart(monthly)
    st.caption('반품 및 취소를 제외한 양수 판매 금액이며 순매출은 아닙니다.')
    st.subheader('원본 전처리 데이터 미리보기')
    show_data(df.head(15))

elif page == '고객 세분화 (K-means)':
    st.title('고객 세분화 | K-means')
    st.caption('Recency · Frequency · Monetary | 로그 변환 및 표준화')
    df = sales()
    n = df['CustomerID'].nunique()
    if n < 2:
        st.warning('군집 분석에 필요한 고객이 부족합니다.')
        st.stop()
    k = st.slider('군집 개수 K', 2, min(10, int(n)), 2) if n > 2 else 2
    with st.spinner('K-means 계산 중...'):
        rfm, summary, sse, iterations, elapsed = cluster_customers(str(locate('cleaned_online_retail.csv')), k)
    cols = st.columns(4)
    cols[0].metric('고객', f'{len(rfm):,}')
    cols[1].metric('실제 군집 수', rfm['Cluster'].nunique())
    cols[2].metric('SSE', f'{sse:,.2f}')
    cols[3].metric('반복 / 계산 시간', f'{iterations}회 / {elapsed:.3f}s')
    st.subheader('군집별 평균 RFM')
    show_data(summary)
    st.caption('군집 번호는 우수 고객 순위가 아닙니다. 평균 RFM으로 해석하세요.')
    if len(summary) >= 2:
        high = summary.sort_values(['AvgMonetary','AvgFrequency','AvgRecency'], ascending=[False,False,True]).iloc[0]
        low = summary.sort_values(['AvgRecency','AvgFrequency','AvgMonetary'], ascending=[False,True,True]).iloc[0]
        st.subheader('군집별 활용 전략 (제안)')
        a,b = st.columns(2)
        a.markdown(f"**Cluster {int(high['Cluster'])} · 평균 구매액 최고**  \n충성 고객 혜택 및 관련 상품 추천을 검토할 수 있습니다.")
        b.markdown(f"**Cluster {int(low['Cluster'])} · 최근 구매 경과일 최장**  \n재방문 쿠폰 또는 리마인드 캠페인을 검토할 수 있습니다.")
        st.caption('RFM 기반 해석 예시이며 실제 이탈 여부나 마케팅 효과를 검증한 결과는 아닙니다.')
    st.bar_chart(summary.set_index('Cluster')['CustomerCount'])
    st.subheader('구매 빈도와 구매 금액')
    plot = rfm.assign(LogFrequency=np.log1p(rfm['Frequency']), LogMonetary=np.log1p(rfm['Monetary']), Group=rfm['Cluster'].astype(str))
    st.scatter_chart(plot, x='LogFrequency', y='LogMonetary', color='Group')
    customer_id = st.selectbox('고객 ID 조회', rfm['CustomerID'].tolist())
    show_data(rfm[rfm['CustomerID'] == customer_id])
    st.download_button('군집 결과 CSV 다운로드', rfm.to_csv(index=False).encode('utf-8-sig'), 'customer_clusters.csv', 'text/csv')

elif page == '연관 상품 (Apriori)':
    st.title('연관 상품 추천 | Apriori')
    st.caption('Support · Confidence · Lift | 직접 구현한 후보 생성 및 가지치기')
    sales()
    path = str(locate('cleaned_online_retail.csv'))
    c1, c2, c3 = st.columns(3)
    support = c1.select_slider('최소 지지도 (%)', [0.5, 1.0, 1.5, 2.0, 3.0, 5.0], value=1.0)
    confidence = c2.slider('최소 신뢰도 (%)', 10, 90, 30, 10)
    max_len = c3.radio('최대 상품 집합 크기', [2, 3], index=1, horizontal=True)
    with st.spinner('빈발 상품 집합 및 연관 규칙 계산 중...'):
        baskets, names = mining_input(path)
        itemsets, elapsed = mine_itemsets(path, support/100, max_len)
        rules = generate_rules(itemsets, confidence/100, 1.0)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric('주문 수', f'{len(baskets):,}')
    c2.metric('빈발 집합', f'{len(itemsets):,}')
    c3.metric('연관 규칙', f'{len(rules):,}')
    c4.metric('집합 계산 시간', f'{elapsed:.3f}s')
    st.caption('Lift ≥ 1 고정. 지지도 0.5%는 계산량이 늘어날 수 있습니다. 시간은 최초 계산값입니다.')
    fmt = lambda code: f'{code} | {names.get(code, code)}'
    options = sorted({code for a in rules['Antecedent'] for code in a})
    if not options:
        st.info('조건을 만족하는 연관 규칙이 없습니다. 지지도 또는 신뢰도를 낮춰 보세요.')
    else:
        items = st.multiselect('장바구니 상품 선택', options, default=[options[0]], format_func=fmt)
        top_n = st.slider('추천 상품 수', 1, 20, 5)
        rec = recommend_basket(items, rules, top_n)
        rec.insert(1, 'Description', rec['StockCode'].map(lambda x: names.get(x,x)))
        st.subheader('함께 구매할 만한 상품')
        if rec.empty:
            st.info('현재 장바구니에 적용할 추천 규칙이 없습니다.')
        else:
            show_data(rec.round(4))
        st.subheader('상위 연관 규칙 (Lift 순)')
        view = rules.head(30).copy()
        for col in ['Antecedent','Consequent']:
            view[col] = view[col].apply(lambda x: ' + '.join(fmt(code) for code in x))
        show_data(view.round(4))
    st.subheader('빈발 상품 집합 크기별 개수')
    if itemsets:
        counts = pd.Series([len(items) for items in itemsets]).value_counts().sort_index()
        st.bar_chart(counts)

elif page == '맞춤형 추천 (Content-based)':
    st.title('콘텐츠 기반 맞춤형 추천')
    st.caption('TF-IDF · Cosine Similarity | 기존 구매 상품 제외')
    paths = [locate(x) for x in ['cb_product_catalog.csv','cb_tfidf_matrix.npy','cb_customer_purchases.csv']]
    if any(p is None for p in paths):
        st.error('상품 목록, TF-IDF 행렬, 고객 구매 이력 파일 3개가 필요합니다.')
        st.stop()
    try:
        catalog, matrix, index, history = load_content(*map(str, paths))
    except ValueError as e:
        st.error(str(e)); st.stop()
    if not history or catalog.empty:
        st.warning('추천에 사용할 상품 또는 고객 구매 이력이 없습니다.'); st.stop()
    mode = st.radio('추천 방식', ['고객 맞춤형', '유사 상품'], horizontal=True)
    top_n = st.slider('추천 상품 수', 1, 20, 5)
    if mode == '고객 맞춤형':
        customer = st.selectbox('고객 ID', sorted(history))
        items = history[customer]
        st.metric('구매한 상품 종류 수', len(items))
        with st.expander('기존 구매 상품 확인'):
            show_data(catalog[catalog['StockCode'].isin(items)])
    else:
        names = catalog.set_index('StockCode')['Description'].to_dict()
        code = st.selectbox('기준 상품', list(index), format_func=lambda x: f'{x} | {names[x]}')
        items = [code]
    rec, profile = content_recommend(items, catalog, matrix, index, top_n)
    st.subheader('추천 결과')
    if rec.empty:
        st.info('추천할 유사 상품이 없습니다.')
    else:
        vocab_for_reason = table('cb_vocabulary.csv', required=False)
        if profile is not None and vocab_for_reason is not None and len(vocab_for_reason) == len(profile):
            words = vocab_for_reason['Word'].to_numpy()
            def reason(code):
                contributions = matrix[index[code]] * profile
                ids = np.argsort(-contributions, kind='stable')[:3]
                return ', '.join(str(words[i]) for i in ids if contributions[i] > 0)
            rec['공통 특징'] = rec['StockCode'].map(reason)
        show_data(rec.round(4))
        st.bar_chart(rec.set_index('Description')['Similarity'])
    vocab = table('cb_vocabulary.csv', required=False)
    if profile is not None and vocab is not None and len(vocab) == len(profile):
        indices = np.argsort(-profile)[:10]
        indices = indices[profile[indices] > 0]
        st.subheader('추천 근거: 주요 특징 키워드')
        st.bar_chart(pd.DataFrame({'Keyword': vocab.iloc[indices]['Word'].to_numpy(), 'Weight': profile[indices]}).set_index('Keyword'))
    st.caption('유사도는 구매 확률이 아니며 상품 설명의 특징 유사성을 나타냅니다.')

else:
    st.title('알고리즘 성능 평가')
    st.caption('Colab에서 수행한 실험 결과를 표시합니다. 현재 메뉴에서 다시 측정하지 않습니다.')

    def line_plot(frame, x, y, y_label, height=240, percent=False):
        plot = frame[[x, y]].dropna().copy()
        if plot.empty:
            st.info('표시할 측정값이 없습니다.')
            return
        ticks = sorted(plot[x].unique().tolist())
        chart = alt.Chart(plot).mark_line(point=True).encode(
            x=alt.X(f'{x}:Q', title=x, axis=alt.Axis(values=ticks, labelAngle=0), scale=alt.Scale(nice=False)),
            y=alt.Y(f'{y}:Q', title=y_label, axis=alt.Axis(format='.1%' if percent else '~g'), scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip(f'{x}:Q'), alt.Tooltip(f'{y}:Q', format='.2%' if percent else '.4f')]
        ).properties(height=height)
        st.altair_chart(chart, use_container_width=True)

    selected = st.radio('평가 알고리즘', ['K-means', 'Apriori', 'Content-based'], horizontal=True, label_visibility='collapsed')
    if selected == 'K-means':
        ev = table('kmeans_evaluation.csv', required=False)
        if ev is None:
            st.info('kmeans_evaluation.csv 파일이 없습니다.')
        else:
            valid = ev.dropna(subset=['SilhouetteScore'])
            if not valid.empty:
                best = valid.loc[valid['SilhouetteScore'].idxmax()]
                a,b,c = st.columns(3)
                a.metric('최고 점수의 K (실험 범위 내)', int(best['K']))
                b.metric('최고 실루엣 점수', f"{best['SilhouetteScore']:.4f}")
                c.metric('해당 K의 SSE', f"{best['SSE']:,.2f}")
                st.info(f"실험한 K 중 K={int(best['K'])}의 실루엣 점수가 가장 높습니다. 엘보우 지점 및 군집 해석 가능성도 함께 고려하세요.")
            left,right = st.columns(2)
            with left:
                st.subheader('엘보우 분석 · SSE')
                line_plot(ev, 'K', 'SSE', 'SSE')
                st.caption('군집 내부 제곱 거리의 합. 감소 폭이 완만해지는 지점을 확인합니다.')
            with right:
                st.subheader('군집 분리도 · Silhouette')
                line_plot(ev, 'K', 'SilhouetteScore', 'Silhouette Score')
                st.caption('높을수록 분리도가 좋습니다. K=1에서는 정의되지 않습니다.')
            st.subheader('실행 시간 (초)')
            line_plot(ev, 'K', 'ExecutionTime', 'Time (s)', height=200)
            st.caption('K별 1회 측정값이며 반복 횟수와 실행 환경에 따라 달라집니다.')
            with st.expander('전체 실험 수치 보기', expanded=True):
                show_data(ev.round(4))
    elif selected == 'Apriori':
        comparison = table('apriori_recommendation_evaluation.csv', required=False)
        if comparison is not None:
            st.subheader('장바구니 추천 성능 · Hit Rate@5')
            cards = st.columns(len(comparison)) if len(comparison) else []
            for card, (_, row) in zip(cards, comparison.iterrows()):
                card.metric(str(row['Method']), f"{row['HitRateAt5']:.2%}")
            st.bar_chart(comparison.set_index('Method')['HitRateAt5'], height=220)
        st.subheader('파라미터 변화 실험')
        for name, title, x, ys in [
            ('apriori_support_evaluation.csv','최소 지지도','MinSupport',['FrequentItemsets','AssociationRules']),
            ('apriori_confidence_evaluation.csv','최소 신뢰도','MinConfidence',['AssociationRules']),
            ('apriori_length_evaluation.csv','최대 집합 크기','MaxLength',['FrequentItemsets','AssociationRules'])]:
            st.markdown(f'**{title}**')
            ev = table(name, required=False)
            if ev is None:
                st.info(f'{name} 파일이 없습니다.'); continue
            st.line_chart(ev.set_index(x)[ys], height=240)
            with st.expander(f'{title} 실험 수치 보기'):
                show_data(ev.round(4))
        st.caption('규칙 개수나 평균 Lift만으로 추천 정확도를 판단할 수 없습니다.')
    else:
        ev = table('cb_recommendation_evaluation.csv', required=False)
        st.subheader('인기 상품 추천과 비교 (Top 5)')
        if ev is None:
            st.info('cb_recommendation_evaluation.csv 파일이 없습니다.')
        else:
            cb = ev[ev['Method'] == 'Content-based']
            if not cb.empty:
                row = cb.iloc[0]
                for card, label, key in zip(st.columns(4), ['Precision@5','Recall@5','Hit Rate@5','Coverage'], ['Precision','Recall','HitRate','Coverage']):
                    card.metric(label, f'{row[key]:.2%}')
            metrics = ['Precision','Recall','HitRate','F1Score']
            st.bar_chart(ev.set_index('Method')[metrics], height=260)
            with st.expander('추천 성능 전체 수치 (Coverage 포함)'):
                show_data(ev.round(4))
        ev = table('cb_topk_evaluation.csv', required=False)
        st.subheader('Top-K 변화에 따른 추천 성능')
        if ev is not None:
            st.line_chart(ev.set_index('K')[['Precision','Recall','HitRate','F1Score']], height=260)
            with st.expander('Top-K 실험 수치 보기'):
                show_data(ev.round(4))
        else:
            st.info('cb_topk_evaluation.csv 파일이 없습니다.')
        ev = table('cb_evaluation_summary.csv', required=False)
        if ev is not None:
            with st.expander('학습/테스트 데이터 및 평가 조건'):
                show_data(ev)
    st.caption('Apriori는 장바구니 완성 평가, Content-based는 시간순 미래 신규 구매 평가이므로 Hit Rate를 직접 비교할 수 없습니다.')
