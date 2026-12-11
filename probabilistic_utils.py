"""Панель товаров, глобальная сеть и вероятностная оценка."""
from pathlib import Path
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

GROUPS = ['Регулярные', 'Умеренные', 'Редкие']
MODELS = ['Seasonal naive', 'Global MLP']


def load_config(path='probabilistic_config.json'):
    return json.loads(Path(path).read_text())


def prepare_panel(df, cfg):
    start = df['InvoiceDate'].min().normalize()
    end = df['InvoiceDate'].max().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(start, end, freq='D', name='date')
    train_end = len(dates) - cfg['validation_days'] - cfg['test_days']
    valid = (df['InvoiceDate'].notna() & df['Quantity'].gt(0)
             & df['UnitPrice'].gt(0) & ~df['InvoiceNo'].str.upper().str.startswith('C')
             & df['StockCode'].str.fullmatch(r'\d{5}[A-Z]{0,2}', na=False))
    sales = df.loc[valid].copy()
    sales['date'] = sales['InvoiceDate'].dt.normalize()
    sales = sales[sales['date'].between(start, end)]
    daily = sales.groupby(['date', 'StockCode'])['Quantity'].sum().unstack(fill_value=0)
    full = daily.reindex(dates, fill_value=0).astype('float32')
    train = full.iloc[:train_end]
    active = train.gt(0).sum()
    first = train.gt(0).idxmax()
    last_origin = max(range(cfg['context'], train_end-cfg['horizon']+1, cfg['train_stride']))
    eligible = (active >= cfg['min_active_train_days']) & (first <= dates[last_origin-cfg['context']])
    panel = full.loc[:, eligible].copy()
    train = panel.iloc[:train_end]
    zero = train.eq(0).mean()
    lo, hi = cfg['group_zero_thresholds']
    groups = pd.Series(np.select([zero < lo, zero < hi], GROUPS[:2], default=GROUPS[2]), index=panel.columns)
    descriptions = sales[sales['date'] < dates[train_end]].groupby('StockCode')['Description'].first()
    stats = pd.DataFrame({'group': groups, 'zero_share': zero, 'mean': train.mean(),
                          'active_days': train.gt(0).sum(), 'max': train.max(),
                          'first_sale': first.reindex(panel.columns), 'description': descriptions.reindex(panel.columns)})
    stats.index.name = 'StockCode'
    audit = pd.Series({'Исходных строк': len(df), 'Строк после очистки': len(sales),
                      'Полных дубликатов сохранено': int(sales.duplicated().sum()),
                      'Товаров после очистки': full.shape[1], 'Товаров в оценке': panel.shape[1],
                      'Исключено товаров': full.shape[1]-panel.shape[1], 'Дней': len(panel)}, name='Количество')
    assert panel.notna().all().all() and (panel >= 0).all().all()
    return panel, stats, audit, train_end


def features(panel, origin, cfg):
    c, h = cfg['context'], cfg['horizon']
    history = panel.iloc[origin-c:origin].to_numpy().T
    assert history.shape[1] == c
    scale = np.maximum(history.mean(axis=1), 1.0)
    dow = panel.index[origin:origin+h].dayofweek.to_numpy()
    calendar = np.eye(7, dtype='float32')[dow].reshape(-1)
    x = np.concatenate([np.log1p(history/scale[:, None]), (history == 0).astype(float),
                        np.log1p(scale[:, None]),
                        np.broadcast_to(calendar, (len(scale), len(calendar)))], axis=1)
    return x.astype('float32'), scale.astype('float32')


def training_arrays(panel, stats, train_end, cfg):
    xs, ys = [], []
    first = panel.index.get_indexer(pd.to_datetime(stats['first_sale']))
    for origin in range(cfg['context'], train_end-cfg['horizon']+1, cfg['train_stride']):
        x, scale = features(panel, origin, cfg)
        # Не учим на окнах до появления товара.
        keep = first <= origin-cfg['context']
        y = panel.iloc[origin:origin+cfg['horizon']].to_numpy().T/scale[:, None]
        xs.append(x[keep]); ys.append(y[keep])
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys).astype('float32'))


class GlobalQuantileMLP(nn.Module):
    def __init__(self, inputs, hidden, horizon):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon*3))

    def forward(self, x):
        raw = self.net(x).reshape(-1, self.horizon, 3)
        # Неотрицательные приращения задают порядок квантилей.
        increments = torch.cat([torch.relu(raw[..., :1]),
                                torch.nn.functional.softplus(raw[..., 1:])], dim=-1)
        return torch.cumsum(increments, dim=-1)


def pinball(actual, predicted, quantiles):
    error = actual[..., None] - predicted
    q = np.asarray(quantiles)
    return np.maximum(q*error, (q-1)*error)


def predict_network(model, panel, origin, cfg):
    x, scale = features(panel, origin, cfg)
    model.eval()
    with torch.no_grad():
        result = model(torch.from_numpy(x)).numpy()*scale[:, None, None]
    return result


def fit_network(panel, stats, train_end, cfg):
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    X, Y = training_arrays(panel, stats, train_end, cfg)
    val_origins = list(range(train_end, train_end+cfg['validation_days'], cfg['horizon']))
    q = torch.tensor(cfg['quantiles'], dtype=torch.float32)
    rows, best_score, best_state, best_info = [], float('inf'), None, None
    for hidden in cfg['hidden_candidates']:
        torch.manual_seed(cfg['seed'])
        model = GlobalQuantileMLP(X.shape[1], hidden, cfg['horizon'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        for epoch in range(1, cfg['epochs']+1):
            model.train()
            order = torch.randperm(len(X)); loss_sum = 0.0
            for indices in order.split(cfg['batch_size']):
                optimizer.zero_grad()
                error = Y[indices, :, None] - model(X[indices])
                loss = torch.maximum(q*error, (q-1)*error).mean()
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                loss_sum += loss.item()*len(indices)
            scores = []
            for origin in val_origins:
                pred = predict_network(model, panel, origin, cfg)
                truth = panel.iloc[origin:origin+cfg['horizon']].to_numpy().T
                scores.append(pinball(truth, pred, cfg['quantiles']).mean())
            score = float(np.mean(scores))
            rows.append({'hidden': hidden, 'epoch': epoch, 'train_scaled_pinball': loss_sum/len(X),
                         'validation_pinball': score})
            if score < best_score:
                best_score, best_state = score, copy.deepcopy(model.state_dict())
                best_info = {'hidden': hidden, 'epoch': epoch, 'validation_pinball': score,
                             'training_windows': len(X), 'inputs': X.shape[1]}
    best = GlobalQuantileMLP(X.shape[1], best_info['hidden'], cfg['horizon'])
    best.load_state_dict(best_state)
    return best, pd.DataFrame(rows), best_info


def predict_baseline(panel, origin, cfg):
    history = panel.iloc[:origin].to_numpy().T
    center = history[:, -7:][:, np.arange(cfg['horizon']) % 7]
    result = np.empty((*center.shape, 3))
    for week in range(2):
        lag = 7*(week+1)
        residuals = history[:, lag:] - history[:, :-lag]
        quantiles = np.quantile(residuals, cfg['quantiles'], axis=1).T
        # P50 остается недельным повтором.
        offsets = quantiles - quantiles[:, 1:2]
        sl = slice(week*7, (week+1)*7)
        result[:, sl] = np.maximum(0, center[:, sl, None] + offsets[:, None, :])
    return result


def evaluate(model, panel, stats, origins, cfg):
    rows = []
    for origin in origins:
        truth = panel.iloc[origin:origin+cfg['horizon']].to_numpy().T
        for name, predicted in [('Seasonal naive', predict_baseline(panel, origin, cfg)),
                                ('Global MLP', predict_network(model, panel, origin, cfg))]:
            assert np.isfinite(predicted).all() and (predicted >= 0).all()
            assert (np.diff(predicted, axis=-1) >= -1e-6).all()
            rows.append(pd.DataFrame({'model': name, 'origin': panel.index[origin-1],
                 'StockCode': np.repeat(panel.columns.to_numpy(), cfg['horizon']),
                 'group': np.repeat(stats['group'].to_numpy(), cfg['horizon']),
                 'date': np.tile(panel.index[origin:origin+cfg['horizon']], panel.shape[1]),
                 'step': np.tile(np.arange(1, cfg['horizon']+1), panel.shape[1]),
                 'actual': truth.ravel(), 'P10': predicted[..., 0].ravel(),
                 'P50': predicted[..., 1].ravel(), 'P90': predicted[..., 2].ravel()}))
    return pd.concat(rows, ignore_index=True)


def metrics(forecasts, cfg, by=('model',)):
    f = forecasts.copy()
    f['MAE'] = (f['actual']-f['P50']).abs()
    losses = pinball(f['actual'].to_numpy(), f[['P10', 'P50', 'P90']].to_numpy(), cfg['quantiles'])
    for i, name in enumerate(['PB10', 'PB50', 'PB90']): f[name] = losses[:, i]
    f['pinball'] = losses.mean(axis=1)
    f['coverage'] = (f['actual'] >= f['P10']) & (f['actual'] <= f['P90'])
    f['width'] = f['P90']-f['P10']
    f['below_P10'] = f['actual'] < f['P10']
    f['above_P90'] = f['actual'] > f['P90']
    columns = ['MAE', 'PB10', 'PB50', 'PB90', 'pinball', 'coverage', 'width', 'below_P10', 'above_P90']
    return f.groupby(list(by), observed=True)[columns].mean().reset_index()
