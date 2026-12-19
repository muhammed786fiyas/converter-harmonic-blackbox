"""Train LR, the paper MLP, the tuned MLP (chosen by 2-cross_validate.py), the comparison MLPs, DT and RF on Vh -> Ih."""
import argparse
import os
import pickle
import time

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from utils import PARAMS_FILE, build_xy, load_params, tuned_name

DATA_FILE = '../data/processed/dataset.npz'
OUT_DIR = '../results/models'


def make_models(p):
    # lbfgs: clearly better than adam on this small dataset (RRMSE 10 % vs 18 % on 400 runs)
    seed = p['split']['seed']
    tr = p['train']
    models = {
        'LR': LinearRegression(),
        'MLP': make_mlp(tr['paper_layers'], tr, seed),
        tuned_name(tr['tuned_layers']): make_mlp(tr['tuned_layers'], tr, seed),
    }
    # Other MLP sizes, trained the same way, for the size comparison on the test set
    for layers in tr.get('compare_layers', []):
        name = tuned_name(layers)
        if name not in models:
            models[name] = make_mlp(layers, tr, seed)
    models['DT'] = DecisionTreeRegressor(max_depth=tr['dt']['max_depth'],
                                         min_samples_leaf=tr['dt']['min_samples_leaf'], random_state=seed)
    models['RF'] = RandomForestRegressor(n_estimators=tr['rf']['n_estimators'], max_depth=tr['rf']['max_depth'],
                                         max_features=tr['rf']['max_features'], random_state=seed, n_jobs=-1)
    return models


def make_mlp(layers, tr, seed):
    return MLPRegressor(hidden_layer_sizes=tuple(layers), activation='tanh', solver=tr['mlp_solver'],
                        max_iter=tr['mlp_max_iter'], max_fun=tr['mlp_max_fun'], random_state=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=DATA_FILE)
    parser.add_argument('--out_dir', default=OUT_DIR)
    parser.add_argument('--params', default=PARAMS_FILE)
    args = parser.parse_args()

    p = load_params(args.params)
    d = np.load(args.data)
    X, Y = build_xy(d, p['features']['extra_inputs'])
    idx = np.arange(len(X))
    train_idx, test_idx = train_test_split(idx, test_size=p['split']['test_size'], random_state=p['split']['seed'])
    print(f'{len(X)} scenarios: {len(train_idx)} train, {len(test_idx)} test, '
          f'{X.shape[1]} inputs, {Y.shape[1]} outputs')

    # Scale outputs too: I1 is ~100x larger than I25 and would otherwise dominate the loss
    sx = StandardScaler().fit(X[train_idx])
    sy = StandardScaler().fit(Y[train_idx])
    Xtr = sx.transform(X[train_idx])
    Ytr = sy.transform(Y[train_idx])
    Xte = sx.transform(X[test_idx])

    os.makedirs(args.out_dir, exist_ok=True)
    preds = {}
    print('=== Training ===')
    for name, model in make_models(p).items():
        t0 = time.time()
        model.fit(Xtr, Ytr)
        fit_s = time.time() - t0
        pred = sy.inverse_transform(model.predict(Xte))
        preds[name] = pred
        r2 = model.score(Xte, sy.transform(Y[test_idx]))
        print(f'{name}: fit {fit_s:.1f} s, test R2 (scaled outputs) {r2:.4f}')
        with open(os.path.join(args.out_dir, f'{name}.pkl'), 'wb') as f:
            pickle.dump({'model': model, 'scaler_x': sx, 'scaler_y': sy}, f)

    out_file = os.path.join(args.out_dir, 'predictions.npz')
    np.savez(out_file, train_idx=train_idx, test_idx=test_idx, Y_test=Y[test_idx],
             names=np.array(list(preds.keys())),
             **{f'pred_{k}': v for k, v in preds.items()})
    print(f'Saved models and {out_file}')


if __name__ == '__main__':
    main()
