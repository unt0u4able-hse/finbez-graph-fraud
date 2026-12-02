import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 1024
MAX_EPOCHS = 60
PATIENCE = 10


@dataclass(frozen=True)
class Config:
    hops: int = 2
    width: int = 128
    blocks: int = 2
    dropout: float = 0.20
    lr: float = 0.001


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.branch(x)


class DirectionalGraphNet(nn.Module):
    def __init__(self, input_size, width, blocks, dropout):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_size, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))
        self.blocks = nn.Sequential(*(ResidualBlock(width, dropout) for _ in range(blocks)))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x):
        return self.output(self.blocks(self.encoder(x))).squeeze(-1)


def set_seed(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)


def select_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна. Проверьте установку CUDA-версии PyTorch или выберите --device cpu.')
    return torch.device(name)


def read_csv(data_dir, suffix, **kwargs):
    name = 'elliptic_txs_' + suffix + '.csv'
    path = data_dir / name
    if path.is_file():
        return pd.read_csv(path, **kwargs)
    with ZipFile(data_dir / (name + '.zip')) as archive:
        with archive.open(name) as file:
            return pd.read_csv(file, **kwargs)


def mean_operator(rows, cols, size):
    graph = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(size, size))
    graph.data.fill(1)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    return sp.diags(1 / np.maximum(degree, 1), format='csr') @ graph


def prepare_inputs(data_dir, hops, normalization=None):
    features = read_csv(data_dir, 'features', header=None, usecols=range(95))
    classes = read_csv(data_dir, 'classes', dtype={'class': str})
    edges = read_csv(data_dir, 'edgelist')
    txid = pd.Index(features[0])
    period = features[1].to_numpy()
    labels = classes.set_index('txId')['class'].reindex(txid)
    assert txid.is_unique and set(labels.unique()) == {'1', '2', 'unknown'}
    y = labels.map({'1': 1, '2': 0, 'unknown': -1}).to_numpy()
    x = features.iloc[:, 2:].to_numpy(dtype=np.float32)
    if normalization is None:
        scaler = StandardScaler().fit(x[period <= 29])
        normalization = {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}
    x -= np.asarray(normalization['mean'], dtype=np.float32)
    x /= np.asarray(normalization['scale'], dtype=np.float32)
    x = np.ascontiguousarray(np.clip(x, -10, 10))

    src = txid.get_indexer(edges['txId1'])
    dst = txid.get_indexer(edges['txId2'])
    assert src.min() >= 0 and dst.min() >= 0 and np.array_equal(period[src], period[dst])
    distinct = src != dst
    incoming = mean_operator(dst[distinct], src[distinct], len(x))
    outgoing = mean_operator(src[distinct], dst[distinct], len(x))

    parts = {}
    for name, start, end in [('train', 1, 29), ('valid', 30, 34), ('test', 35, 49)]:
        mask = (period >= start) & (period <= end) & (y >= 0)
        parts[name] = {'x': [x[mask]], 'y': y[mask]}

    in_values = out_values = x
    for _ in range(hops):
        in_values = incoming @ in_values
        out_values = outgoing @ out_values
        for name, start, end in [('train', 1, 29), ('valid', 30, 34), ('test', 35, 49)]:
            mask = (period >= start) & (period <= end) & (y >= 0)
            parts[name]['x'].extend([in_values[mask], out_values[mask]])

    for part in parts.values():
        part['x'] = np.ascontiguousarray(np.concatenate(part['x'], axis=1))
        assert np.isfinite(part['x']).all()
    return parts, normalization


def create_model(config, input_size):
    return DirectionalGraphNet(input_size, config.width, config.blocks, config.dropout)


def predict(model, x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch).sigmoid() for batch in x.split(BATCH_SIZE)]).cpu().numpy()


def train_model(config, parts, device, seed):
    set_seed(seed)
    cols = (1 + 2 * config.hops) * 93
    train = parts['train']
    x_train = torch.from_numpy(train['x'][:, :cols].copy()).to(device)
    y_train = torch.from_numpy(train['y']).float().to(device)
    y_valid = parts['valid']['y']
    x_valid = torch.from_numpy(parts['valid']['x'][:, :cols].copy()).to(device)
    model = create_model(config, cols).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.001)
    positive = float(y_train.sum().item())
    class_weight = (len(y_train) - positive) / positive
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(class_weight, device=device))
    shuffle = torch.Generator(device='cpu').manual_seed(seed)
    best_ap = -1
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=shuffle).to(device)
        for indices in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()

        val_prob = predict(model, x_valid)
        ap = average_precision_score(y_valid, val_prob)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, {'epoch': best_epoch, 'epochs_run': epoch, 'validation_ap': best_ap}


def choose_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total,
                   out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.argmax(f1)])


def score_test(y, probability, threshold):
    pred = probability >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    _, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(ap=average_precision_score(y, probability), precision=float(precision),
                recall=float(recall), f1=float(f1), tp=int(tp), fp=int(fp), fn=int(fn))


def saved_predictions(data_dir, output_dir, device):
    checkpoint = torch.load(output_dir / 'graph_net_weights.pt', map_location='cpu', weights_only=True)
    set_seed(checkpoint['seed'])
    parts, _ = prepare_inputs(data_dir, checkpoint['config']['hops'], checkpoint['normalization'])
    model = torch.jit.load(str(output_dir / 'graph_net_model.pt'), map_location=device)
    outputs = {}
    for name in ('valid', 'test'):
        part = parts[name]
        values = torch.from_numpy(part['x']).to(device)
        outputs[name] = (part['y'], predict(model, values))
    return outputs, checkpoint['threshold']


def run(data_dir, output_dir, device, seed):
    set_seed(seed)
    print('Устройство:', torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU', flush=True)
    parts, normalization = prepare_inputs(data_dir, 2)
    base = Config()
    configs = [base, replace(base, hops=1), replace(base, width=64), replace(base, width=256),
               replace(base, blocks=3), replace(base, dropout=0.35),
               replace(base, lr=0.0003), replace(base, lr=0.003)]
    runs = []
    best_ap = -1
    for config in configs:
        model, stats = train_model(config, parts, device, seed)
        runs.append(asdict(config) | stats)
        print(asdict(config), '| эпоха:', stats['epoch'], '| AP:', round(stats['validation_ap'], 4), flush=True)
        if stats['validation_ap'] > best_ap:
            best_ap = stats['validation_ap']
            best_config, best_stats = config, stats
            best_model = model.to('cpu')

    repeated, repeated_stats = train_model(best_config, parts, device, seed)
    repeated = repeated.to('cpu')
    same_weights = all(torch.equal(value, repeated.state_dict()[key])
                       for key, value in best_model.state_dict().items())
    assert same_weights and best_stats == repeated_stats

    cols = (1 + 2 * best_config.hops) * 93
    best_model = best_model.to(device)
    val_prob = predict(best_model, torch.from_numpy(parts['valid']['x'][:, :cols].copy()).to(device))
    threshold = choose_threshold(parts['valid']['y'], val_prob)
    test_prob = predict(best_model, torch.from_numpy(parts['test']['x'][:, :cols].copy()).to(device))
    metrics = score_test(parts['test']['y'], test_prob, threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    best_model = best_model.to('cpu').eval()
    checkpoint = {'config': asdict(best_config), 'input_size': cols, 'seed': seed,
                  'threshold': threshold, 'normalization': normalization,
                  'epoch': best_stats['epoch'], 'state_dict': best_model.state_dict()}
    weights_path = output_dir / 'graph_net_weights.pt'
    model_path = output_dir / 'graph_net_model.pt'
    torch.save(checkpoint, weights_path)
    torch.jit.script(best_model).save(str(model_path))

    reloaded = torch.load(weights_path, map_location='cpu', weights_only=True)
    restored = create_model(Config(**reloaded['config']), reloaded['input_size'])
    restored.load_state_dict(reloaded['state_dict'])
    sample = torch.from_numpy(parts['test']['x'][:32, :cols].copy())
    saved_model = torch.jit.load(str(model_path), map_location='cpu')
    expected = predict(best_model, sample)
    np.testing.assert_array_equal(predict(restored, sample), expected)
    np.testing.assert_array_equal(predict(saved_model, sample), expected)

    report = {'seed': seed, 'device': str(device), 'hardware': hardware, 'torch': str(torch.__version__),
              'batch_size': BATCH_SIZE, 'max_epochs': MAX_EPOCHS, 'patience': PATIENCE,
              'candidates': runs, 'best': asdict(best_config) | best_stats,
              'repeat_same_weights': same_weights, 'threshold': threshold, 'test': metrics}
    (output_dir / 'graph_net_experiments.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Тест:', metrics, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'models')
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, select_device(args.device), args.seed)


if __name__ == '__main__':
    main()
