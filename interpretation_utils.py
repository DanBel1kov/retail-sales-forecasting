"""Глобальный DLinear и проверка вкладов прогноза."""
from pathlib import Path
import copy
import json
import hashlib

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


MODEL = 'DLinear'
BASELINE = 'Seasonal naive'
COMPONENTS = ['level', 'trend', 'seasonal', 'clip']


def load_homework4(root):
    root = Path(root)
    folder = root / 'data/processed/probabilistic'
    panel = pd.read_csv(folder / 'panel.csv.gz', index_col=0, parse_dates=True).astype('float32')
    panel.columns = panel.columns.astype(str)
    products = pd.read_csv(folder / 'products.csv', dtype={'StockCode': str}).set_index('StockCode').loc[panel.columns]
    meta = json.loads((root / 'results/probabilistic/metadata.json').read_text())
    splits = pd.read_csv(root / 'results/probabilistic/splits.csv')
    origins = pd.read_csv(root / 'results/probabilistic/origins.csv')
    indices = {part: [panel.index.get_loc(pd.Timestamp(d)) for d in table['Начало прогноза']]
               for part, table in origins.groupby('Часть')}
    train_end = panel.index.get_loc(pd.Timestamp(splits.loc[splits['Часть'].eq('train'), 'Конец'].iloc[0]))+1
    baseline = pd.read_csv(root / 'results/probabilistic/forecasts.csv', dtype={'StockCode': str},
                           parse_dates=['date', 'origin'])
    baseline = baseline[baseline['model'].eq(BASELINE)].copy()
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [folder/'panel.csv.gz', folder/'products.csv', root/'results/probabilistic/origins.csv']}
    assert list(products.index) == list(panel.columns)
    assert panel.index.equals(pd.date_range(panel.index[0], panel.index[-1], freq='D'))
    return panel, products, meta, splits, indices, train_end, baseline, hashes


def context_arrays(panel, origin, context):
    history = panel.iloc[origin-context:origin].to_numpy().T
    assert history.shape[1] == context
    scale = np.maximum(history.mean(axis=1), 1.0)
    return history/scale[:, None], scale


def training_arrays(panel, products, train_end, inherited):
    c, h = inherited['context'], inherited['horizon']
    first = panel.index.get_indexer(pd.to_datetime(products['first_sale']))
    xs, ys, counts = [], [], np.zeros(panel.shape[1], dtype=int)
    for origin in range(c, train_end-h+1, inherited['train_stride']):
        x, scale = context_arrays(panel, origin, c)
        keep = first <= origin-c
        counts += keep
        xs.append(x[keep])
        ys.append(panel.iloc[origin:origin+h].to_numpy().T[keep]/scale[keep, None])
    assert (counts > 0).all()
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


class GlobalDLinear(nn.Module):
    def __init__(self, context, horizon, kernel):
        super().__init__()
        assert kernel % 2 == 1
        self.kernel = kernel
        self.trend = nn.Linear(context, horizon)
        self.seasonal = nn.Linear(context, horizon)
        # Начальный прогноз близок к среднему контекста.
        for layer in [self.trend, self.seasonal]:
            nn.init.constant_(layer.weight, 1/context)
            nn.init.zeros_(layer.bias)

    def decompose(self, x):
        padded = F.pad(x[:, None, :], (self.kernel//2, self.kernel//2), mode='replicate')
        slow = F.avg_pool1d(padded, self.kernel, stride=1).squeeze(1)
        return slow, x-slow

    def parts(self, x):
        slow, residual = self.decompose(x)
        return self.trend(slow), self.seasonal(residual)

    def forward(self, x):
        slow, residual = self.parts(x)
        return slow+residual


def predict_components(model, panel, origin, inherited):
    x, scale = context_arrays(panel, origin, inherited['context'])
    model.eval()
    with torch.no_grad():
        t, r = model.parts(torch.from_numpy(x))
        direct = np.maximum(model(torch.from_numpy(x)).numpy().astype('float64')*scale[:, None], 0)
    # Возвращаем обе ветви в исходные штуки.
    slow = t.numpy().astype('float64')*scale[:, None]
    seasonal = r.numpy().astype('float64')*scale[:, None]
    level = np.broadcast_to(panel.iloc[origin-inherited['context']:origin].to_numpy().T.mean(axis=1)[:, None], slow.shape).astype('float64')
    trend = slow-level
    raw = slow+seasonal
    prediction = np.maximum(raw, 0)
    clip = prediction-raw
    np.testing.assert_allclose(prediction, direct, rtol=2e-6, atol=1e-4)
    return {'level': level, 'trend': trend, 'seasonal': seasonal, 'clip': clip,
            'raw': raw, 'prediction': prediction, 'scale': scale}


def fit_model(panel, products, train_end, val_origins, inherited, cfg):
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    np.random.seed(cfg['seed'])
    X, Y = training_arrays(panel, products, train_end, inherited)
    history, best_score, best_state, selected = [], float('inf'), None, None
    for kernel in cfg['moving_average_candidates']:
        torch.manual_seed(cfg['seed'])
        model = GlobalDLinear(inherited['context'], inherited['horizon'], kernel)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        for epoch in range(1, cfg['epochs']+1):
            model.train(); total = 0.0
            for indices in torch.randperm(len(X)).split(cfg['batch_size']):
                optimizer.zero_grad()
                loss = (model(X[indices])-Y[indices]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
                optimizer.step()
                total += loss.item()*len(indices)
            scores = []
            for origin in val_origins:
                pred = predict_components(model, panel, origin, inherited)['prediction']
                actual = panel.iloc[origin:origin+inherited['horizon']].to_numpy().T
                scores.append(np.abs(actual-pred).mean())
            score = float(np.mean(scores))
            history.append({'kernel': kernel, 'epoch': epoch, 'train_scaled_MSE': total/len(X), 'validation_MAE': score})
            if score < best_score:
                best_score, best_state = score, copy.deepcopy(model.state_dict())
                selected = {'kernel': kernel, 'epoch': epoch, 'validation_MAE': score, 'training_windows': len(X)}
    best = GlobalDLinear(inherited['context'], inherited['horizon'], selected['kernel'])
    best.load_state_dict(best_state)
    return best, pd.DataFrame(history), selected


def evaluate(model, panel, products, test_origins, inherited, baseline):
    rows = []
    h = inherited['horizon']
    for origin in test_origins:
        p = predict_components(model, panel, origin, inherited)
        row = {'model': MODEL, 'StockCode': np.repeat(panel.columns.to_numpy(), h),
               'group': np.repeat(products['group'].to_numpy(), h), 'origin': panel.index[origin-1],
               'date': np.tile(panel.index[origin:origin+h], panel.shape[1]),
               'step': np.tile(np.arange(1, h+1), panel.shape[1]),
               'actual': panel.iloc[origin:origin+h].to_numpy().T.ravel()}
        row.update({name: p[name].ravel() for name in COMPONENTS+['raw', 'prediction']})
        rows.append(pd.DataFrame(row))
    components = pd.concat(rows, ignore_index=True)
    columns = ['model', 'StockCode', 'group', 'origin', 'date', 'step', 'actual', 'prediction']
    baseline = baseline.rename(columns={'P50': 'prediction'})[columns].copy()
    keys = ['StockCode', 'origin', 'date', 'step']
    check = components.merge(baseline, on=keys, suffixes=('_new', '_old'), validate='one_to_one')
    assert len(check) == len(components) == len(baseline)
    np.testing.assert_array_equal(check['actual_new'], check['actual_old'])
    assert check['group_new'].eq(check['group_old']).all()
    np.testing.assert_allclose(components[COMPONENTS].sum(axis=1), components['prediction'], atol=1e-9)
    return components, pd.concat([components[columns], baseline], ignore_index=True)


def score_forecasts(forecasts, panel, train_end):
    scale = panel.iloc[:train_end].diff(7).abs().mean()
    assert (scale > 0).all()
    f = forecasts.copy()
    f['MAE'] = (f['actual']-f['prediction']).abs()
    f['MASE'] = f['MAE']/f['StockCode'].map(scale)
    tables = {'overall': f.groupby('model')[['MAE', 'MASE']].mean().reset_index(),
              'groups': f.groupby(['model', 'group'])[['MAE', 'MASE']].mean().reset_index(),
              'products': f.groupby(['model', 'StockCode', 'group'])[['MAE', 'MASE']].mean().reset_index(),
              'steps': f.groupby(['model', 'step'])[['MAE', 'MASE']].mean().reset_index(),
              'origins': f.groupby(['model', 'origin'])[['MAE', 'MASE']].mean().reset_index()}
    return tables, scale


def ambiguity_check(model, panel, origins, inherited, shift):
    shifted = copy.deepcopy(model)
    with torch.no_grad():
        shifted.trend.bias.add_(shift)
        shifted.seasonal.bias.sub_(shift)
    rows = []
    for origin in origins:
        before = predict_components(model, panel, origin, inherited)
        after = predict_components(shifted, panel, origin, inherited)
        difference = np.abs(after['prediction']-before['prediction'])
        np.testing.assert_allclose(after['prediction'], before['prediction'], rtol=2e-5, atol=1e-4)
        rows.append({'origin': panel.index[origin-1], 'max_prediction_change': difference.max(),
                     'mean_prediction_change': difference.mean(),
                     'mean_trend_change': np.abs(after['trend']-before['trend']).mean(),
                     'mean_seasonal_change': np.abs(after['seasonal']-before['seasonal']).mean()})
    return pd.DataFrame(rows)
