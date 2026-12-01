"""Построение и согласование иерархии продаж."""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import analysis_utils as au

LEAVES = ['uk', 'ireland', 'france', 'germany', 'other']
CHILDREN = {
    'total': ['uk_ireland', 'other_markets'],
    'uk_ireland': ['uk', 'ireland'],
    'other_markets': ['france', 'germany', 'other'],
}
LABELS = {
    'total': 'Все продажи товара',
    'uk_ireland': 'UK и Ирландия',
    'other_markets': 'Остальные рынки',
    'uk': 'Великобритания',
    'ireland': 'Ирландия',
    'france': 'Франция',
    'germany': 'Германия',
    'other': 'Другие страны',
}
LEVELS = {'total': 'Всего', 'uk_ireland': 'Группы', 'other_markets': 'Группы',
          **{node: 'Конечные узлы' for node in LEAVES}}
COUNTRIES = {'United Kingdom': 'uk', 'EIRE': 'ireland', 'France': 'france', 'Germany': 'germany'}
METHODS = ['Без согласования', 'Bottom-Up', 'Top-Down', 'OLS', 'OLS >= 0']


def summing_matrix():
    nodes = list(CHILDREN) + LEAVES
    matrix = pd.DataFrame(0.0, index=nodes, columns=LEAVES)
    matrix.index.name = 'node'

    def fill(node):
        if node in LEAVES:
            matrix.loc[node, node] = 1.0
        else:
            for child in CHILDREN[node]:
                fill(child)
                matrix.loc[node] += matrix.loc[child]

    fill('total')
    assert np.linalg.matrix_rank(matrix) == len(LEAVES)
    return matrix


def build_hierarchy(df):
    _, sales, quality, coverage, series = au.prepare_series(df)
    dates = series['День'].index
    sales = sales.loc[sales['InvoiceDate'].dt.normalize().isin(dates)].copy()
    assert sales['Country'].notna().all()
    sales['leaf'] = sales['Country'].map(COUNTRIES).fillna('other')
    sales['date'] = sales['InvoiceDate'].dt.normalize()
    bottom = sales.groupby(['date', 'leaf'])['Quantity'].sum().unstack(fill_value=0)
    bottom = bottom.reindex(index=dates, columns=LEAVES, fill_value=0).astype(float)
    S = summing_matrix()
    hierarchy = pd.DataFrame(bottom.to_numpy() @ S.to_numpy().T,
                             index=dates, columns=S.index).asfreq('D')
    np.testing.assert_allclose(hierarchy['total'], series['День'])
    mapping = sales[['Country', 'leaf']].drop_duplicates().sort_values(['leaf', 'Country'])
    return hierarchy, S, mapping, quality


def hierarchy_edges():
    return pd.DataFrame([{'Родитель': parent, 'Потомок': child,
                          'Название родителя': LABELS[parent], 'Название потомка': LABELS[child]}
                         for parent, children in CHILDREN.items() for child in children])


def coherence_errors(values):
    return pd.DataFrame({parent: values[parent] - values[children].sum(axis=1)
                         for parent, children in CHILDREN.items()}, index=values.index)


def historical_shares(train):
    amounts = train[LEAVES].sum()
    assert amounts.sum() > 0
    return amounts / amounts.sum()


def reconcile(base, S, method, shares=None):
    A = S.to_numpy()
    base = base.loc[:, S.index]
    if method == 'Без согласования':
        return base.copy()
    if method == 'Bottom-Up':
        bottom = base[LEAVES].to_numpy()
    elif method == 'Top-Down':
        weights = shares.reindex(LEAVES).to_numpy()
        assert np.isclose(weights.sum(), 1) and (weights >= 0).all()
        bottom = base['total'].to_numpy()[:, None] * weights
    elif method == 'OLS':
        # Решаем систему без явного обращения матрицы.
        bottom = np.linalg.lstsq(A, base.to_numpy().T, rcond=None)[0].T
    elif method == 'OLS >= 0':
        # Ограничиваем конечные узлы, затем суммируем.
        bottom = np.array([nnls(A, row)[0] for row in base.to_numpy()])
    else:
        raise ValueError(f'Неизвестный метод: {method}')
    return pd.DataFrame(bottom @ A.T, index=base.index, columns=S.index)


def node_metrics(actual, predicted, train):
    error = actual - predicted
    scale = train.diff(7).abs().mean()
    assert (scale > 0).all()
    result = pd.DataFrame({'MAE': error.abs().mean(), 'RMSE': np.sqrt((error ** 2).mean()),
                           'MASE': error.abs().mean() / scale})
    result.index.name = 'Узел'
    result = result.reset_index()
    result['Название'] = result['Узел'].map(LABELS)
    result['Уровень'] = result['Узел'].map(LEVELS)
    return result


def run_hierarchy_experiment(hierarchy, S, horizon=31):
    forecasts, scores, checks, splits, shares_rows, warning_rows = [], [], [], [], [], []
    origins = [len(hierarchy) - horizon - offset for offset in [14, 7, 0]]
    for fold, origin in enumerate(origins, 1):
        train = hierarchy.iloc[:origin]
        actual = hierarchy.iloc[origin:origin + horizon]
        assert train.index.max() < actual.index.min() and len(actual) == horizon
        splits.append({'Окно': fold, 'Начало обучения': train.index.min(),
                       'Конец обучения': train.index.max(), 'Дней обучения': len(train),
                       'Начало теста': actual.index.min(), 'Конец теста': actual.index.max(),
                       'Горизонт': horizon})
        shares = historical_shares(train)
        shares_rows.extend({'Окно': fold, 'Узел': node, 'Доля': value} for node, value in shares.items())
        for model in au.MODELS:
            base = pd.DataFrame(index=actual.index, columns=S.index, dtype=float)
            for node in S.index:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    base[node] = au.forecast_model(train[node], actual.index, 'День', model)
                for warning in caught:
                    warning_rows.append({'Окно': fold, 'Модель': model, 'Узел': node,
                                         'Предупреждение': str(warning.message)})
            for method in METHODS:
                predicted = reconcile(base, S, method, shares)
                gaps = coherence_errors(predicted).abs()
                maximum_gap = float(gaps.to_numpy().max())
                if method != 'Без согласования':
                    assert maximum_gap < 1e-8
                if method == 'Bottom-Up':
                    np.testing.assert_allclose(predicted[LEAVES], base[LEAVES])
                if method == 'Top-Down':
                    np.testing.assert_allclose(predicted['total'], base['total'])
                if method != 'OLS':
                    assert predicted.to_numpy().min() >= -1e-8
                assert np.isfinite(predicted.to_numpy()).all()
                checks.append({'Окно': fold, 'Модель': model, 'Метод': method,
                               'Максимальная невязка': maximum_gap,
                               'Средняя невязка': float(gaps.to_numpy().mean()),
                               'Отрицательных прогнозов': int((predicted < -1e-8).sum().sum()),
                               'Средняя поправка': float((predicted - base).abs().to_numpy().mean())})
                metric = node_metrics(actual, predicted, train)
                scores.append(metric.assign(Окно=fold, Модель=model, Метод=method))
                for node in S.index:
                    forecasts.append(pd.DataFrame({
                        'Окно': fold, 'Модель': model, 'Метод': method, 'Узел': node,
                        'Уровень': LEVELS[node], 'Дата прогноза': train.index.max(),
                        'Дата': actual.index, 'Шаг': np.arange(1, horizon + 1),
                        'Факт': actual[node].to_numpy(), 'Прогноз': predicted[node].to_numpy()}))
    return {'forecasts': pd.concat(forecasts, ignore_index=True),
            'metrics_nodes': pd.concat(scores, ignore_index=True),
            'coherence': pd.DataFrame(checks), 'splits': pd.DataFrame(splits),
            'shares': pd.DataFrame(shares_rows),
            'warnings': pd.DataFrame(warning_rows, columns=['Окно', 'Модель', 'Узел', 'Предупреждение'])}
