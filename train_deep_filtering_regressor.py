
import re
import sys
import json
import pickle
import tables
import joblib
import logging
import numpy as np
import pandas as pd
from sklearn import linear_model as LM
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch import nn, optim

if torch.mps.is_available():
    device = torch.device('mps')
elif torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
dtype = torch.float32
real = np.float32

import deep_filtering
from deep_filtering import *


__all__ = ['load_h5_file', 'load_measure', 'load_data', 'reshape_data']


_NAMES = {'H': 'inertia', 'E': 'energy', 'M': 'momentum'}
_UNITS = {'H': 's', 'E': 'MWs', 'M': 'MWs2'}
_LATEX_UNITS = {'H': '$s$', 'E': '$MW\\cdot s$', 'M': '$MW\\cdot s^2$'}
_COEFFS = {'H': 1, 'E': 1e-3, 'M': 1e-3}


def load_h5_file(
        fname,
        stop_time=None,
        var_name_patterns=None,
        var_name_skip_patterns=None,
        max_n_vars=None,
        dtype=real,
):
    if var_name_patterns is None:
        var_name_patterns = ['^[A-Za-z0-9_]*$']
    if var_name_skip_patterns is None:
        var_name_skip_patterns = []
    if max_n_vars is not None and max_n_vars <= 0:
        raise ValueError('max_n_vars must be > 0')
    with tables.open_file(fname, 'r') as fid:
        parameters = fid.root.parameters.read()
        time = fid.root.time.read()
        dt = time[1] - time[0]
        if stop_time is not None:
            # how many blocks to load
            start = 0
            stop = int(np.ceil(stop_time / time[-1]))
            # max number of samples
            n_samples = int(np.ceil(stop_time / dt)) + 1
        else:
            start = stop = n_samples = None
        var_names, X = [], []
        for child in fid.root:
            if (child.name not in ('time', 'parameters') and
                any(re.match(pattern, child.name) is not None for pattern in var_name_patterns) and
                all(re.search(pattern, child.name) is None for pattern in var_name_skip_patterns)):
                var_names.append(child.name)
                x = child.read(start, stop)
                # check shape of x to make sure that we flatten appropriately
                order = 'C' if x.shape[0] < x.shape[1] else 'F'
                if n_samples is not None:
                    X.append(x.flatten(order)[:n_samples])
                else:
                    X.append(x.flatten(order))
                if max_n_vars is not None and len(X) == max_n_vars:
                    break
    if len(X) == 0:
        raise Exception('No variable matches patterns provided')
    idx = [var_names.index(_) for _ in sorted(var_names)]
    var_names = [var_names[i] for i in idx]
    X = np.vstack([X[i] for i in idx]).astype(dtype)
    time = (np.arange(X[0].size) * dt).astype(dtype)
    return time, X, var_names, parameters


def load_measures(fname, meas_names=['M']):
    long_to_short = {'inertia': 'H', 'energy': 'E', 'momentum': 'M'}
    with open(fname) as fid:
        D = json.load(fid)
    meas = []
    for name in meas_names:
        try:
            meas.append(D[name])
        except:
            key = name.lower()
            if key in long_to_short:
                meas.append(D[long_to_short[key]])
            else:
                raise KeyError(f"Unknown measure name '{name}'")
    return meas


def load_data(
        data_dirs,
        data_file_patterns,
        measure_file='HEM.json',
        measure_names=['M'],
        stop_time=None,
        var_name_patterns=None,
        var_name_skip_patterns=None,
        max_n_vars=None,
):
    X, y, var_names = [], [], []
    for D in data_dirs:
        data_files = filter(
            lambda f: any(re.match(pattern, f.name) is not None for pattern in data_file_patterns),
            D.glob('*.h5'),
        )
        meas = load_measures(D / measure_file, measure_names)
        cnt = 0
        for fname in data_files:
            time, x, names, _ = load_h5_file(
                fname,
                stop_time,
                var_name_patterns,
                var_name_skip_patterns,
                max_n_vars,
            )
            X.append(x)
            y.append(meas)
            var_names.append(names)
            cnt += 1
    if len(X) > 0:
        dt = time[1] - time[0]
        y = np.array(y) * np.array([_COEFFS[name] for name in measure_names])
        if not all(var_names[0] == names for names in var_names):
            print(f'{progname}: not all files contain the same variables.')
            sys.exit(1)
        var_names = var_names[0]
    else:
        dt = None
    return X, y, var_names, dt


def reshape_data(X, y, trial_dur, dt):
    n_outputs = y.shape[1]
    n_samples_per_trial = int(np.ceil(trial_dur / dt)) + 1
    n_vars, n_samples = X[0].shape
    n_trials = n_samples // n_samples_per_trial
    X = np.concat(
        [x[:, :n_trials * n_samples_per_trial].reshape(n_vars, -1, n_samples_per_trial) for x in X],
        axis=1,
    ).transpose((1, 0, 2))
    y = np.tile(y, (n_trials,)).flatten().reshape(-1, n_outputs)
    return X, y


def make_experiment_dir(base_dir='.', suffix_len=12):
    base_dir = Path(base_dir)
    base_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    suffix = ''
    A, Z = ord('A'), ord('Z')
    a, z = ord('a'), ord('z')
    zero, nine = ord('0'), ord('9')
    with open('/dev/random', 'rb') as fid:
        while True:
            try:
                b = ord(fid.read(1).decode('ascii'))
                if (a <= b and b <= z) or (A <= b and b <= Z) or (zero <= b and b <= nine):
                    suffix += chr(b)
                    if len(suffix) == suffix_len:
                        break
            except:
                pass
    expt_dir = base_dir / suffix
    expt_dir.mkdir(mode=0o755, exist_ok=False)
    return expt_dir


def train_predict_linear_model(dloaders, dtype=real):
    X, Y = {}, {}
    unique = False
    for name, loader in dloaders.items():
        x, y = loader.dataset.tensors
        if unique:
            Y[name], idx = np.unique(
                np.asarray(y, dtype=dtype),
                return_index=True,
                axis=0,
            )
            X[name] = np.asarray(x[idx], dtype=dtype).reshape(idx.size, -1)
        else:
            X[name] = np.asarray(x, dtype=dtype).reshape(len(x), -1)
            Y[name] = np.asarray(y, dtype=dtype)
    alpha = np.logspace(-3, 3, 31)
    best_err = 1e6
    for a in alpha:
        lm = LM.Ridge(a)
        lm.fit(X['train'], Y['train'])
        Y_val_pred = lm.predict(X['val'])
        err = np.mean((Y['val'] - Y_val_pred) ** 2)
        if err < best_err:
            best_err = err
            best_alpha = a
            best_lm = lm
    Y_test_pred = best_lm.predict(X['test'])
    if Y_test_pred.ndim == 1:
        Y_test_pred = Y_test_pred.reshape(-1, 1)
    return Y['test'], Y_test_pred, best_lm


def regression_metrics(y_true, y_pred, multioutput='raw_values'):
    from sklearn.metrics import (
        mean_squared_error,
        root_mean_squared_error,
        mean_absolute_error,
        mean_absolute_percentage_error,
        r2_score,
    )
    from scipy.stats import pearsonr
    return {
        'mse': mean_squared_error(y_true, y_pred, multioutput=multioutput),
        'rmse': root_mean_squared_error(y_true, y_pred, multioutput=multioutput),
        'mae': mean_absolute_error(y_true, y_pred, multioutput=multioutput),
        'mape': mean_absolute_percentage_error(y_true, y_pred, multioutput=multioutput),
        'R2': r2_score(y_true, y_pred, multioutput=multioutput),
        'pearson_r': pearsonr(y_true, y_pred).statistic,
    }


progname = Path(sys.argv[0]).name

def usage(exit_code=None):
    prefix = 'usage: {}'.format(progname)
    print('{} [-h | --help] [--max-cores <value>] [--compare-lm]'.format(prefix))
    print('{} [--mlp-only] [-o | --outdir <dir>] config_file'.format(' ' * len(prefix)))
    if exit_code is not None:
        sys.exit(exit_code)


if __name__ == '__main__':

    # default values
    max_cores = None
    out_dir = 'experiments/deep_filtering'
    mlp_only = False
    compare_lm = False

    n_args = len(sys.argv)
    i = 1
    while i < n_args:
        arg = sys.argv[i]
        if arg in ('-h', '--help'):
            usage(0)
        elif arg in ('-o', '--outdir'):
            i += 1
            out_dir = sys.argv[i]
        elif arg == "--max-cores":
            i += 1
            max_cores = int(sys.argv[i])
            if max_cores <= 0:
                print(f'{progname}: max number of cores must be > 0.')
                sys.exit(1)
        elif arg == '--mlp-only':
            mlp_only = True
        elif arg == '--compare-lm':
            compare_lm = True
        elif arg.startswith('-'):
            print(f"{progname}: unknown option '{arg}.'")
            sys.exit(1)
        else:
            break
        i += 1

    if i == n_args:
        print(f'{progname}: you must specify a configuration file.')
        sys.exit(1)

    config_file = Path(sys.argv[i])
    if not config_file.exists():
        print(f'{progname}: {config_file}: no such file.')
        sys.exit(1)

    with open(config_file) as fid:
        config = json.load(fid)

    expt_dir = make_experiment_dir(out_dir)
    print(f'Will save experiment results to {expt_dir}.')
    checkpoint_path = expt_dir / 'best_model.pt'
    logger_path = expt_dir / 'output.log'
    logger = logging.getLogger()
    logging.basicConfig(filename=logger_path, level=logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    if max_cores is not None:
        torch.set_num_threads(max_cores)
        logger.info(f'Maximum number of cores set to {max_cores}.')

    try:
        base_data_dir = Path(config['base_data_dir'])
    except:
        base_data_dir = Path('.')
    data_file_patterns = config['data_file_patterns']
    data_dirs = sorted([base_data_dir / d for d in config['data_dirs']])
    n_data_dirs = len(data_dirs)
    logger.info(f'Number of data directories: {n_data_dirs}.')

    trial_dur = config['trial_dur']   # [s]
    if 'max_n_trials_per_file' in config:
        stop_time = config['max_n_trials_per_file'] * trial_dur
    else:
        stop_time = None
    measure_file = config['measure_file']
    measure_names = config['measure_names']

    X, y, var_names, dt = load_data(
        data_dirs,
        data_file_patterns,
        measure_file,
        measure_names,
        stop_time,
        var_name_patterns=config['var_name_patterns'] if 'var_name_patterns' in config else None,
        var_name_skip_patterns=config['var_name_skip_patterns'] if 'var_name_skip_patterns' in config else None,
        max_n_vars=config['max_n_vars'] if 'max_n_vars' in config else None,
    )
    X, y = reshape_data(X, y, trial_dur, dt)
    N, C, L = X.shape
    _, n_outputs = y.shape
    logger.info(f'Number of trials: {N}')
    logger.info(f'Number of channels: {C}')
    logger.info(f'Sequence length: {L}')
    logger.info(f'Number of outputs: {n_outputs}')

    # data parameters
    batch_size = config['batch_size']
    scale_target = config['scale_target']
    data_loaders, scalers = make_dataloaders(
        X,
        y,
        val_size=0.15,
        test_size=0.15,
        batch_size=batch_size,
        scale_target=scale_target,
        device=device,
        dtype=dtype,
    )
    joblib.dump(scalers['x'], expt_dir / 'x_scaler.joblib')
    if scale_target:
        joblib.dump(scalers['y'], expt_dir / 'y_scaler.joblib')

    mlp_head_cfg = dict(
        hidden_units=config['model']['hidden_units'],
        num_outputs=y.shape[1],
        use_activation=True,
        negative_slope=0.01,
    )
    if not mlp_only:
        # default configuration: 'shallow' model from original paper
        cfg = dict(
            deep_filtering._PAPER_CONFIGS['shallow'],
            pool_size=4,
            stride=1,
            padding=0,
        )
        # override any parameter of default configuration with those
        # provided in the configuration file
        cfg.update(config['model'])
        # add the parameters of the MLP head
        cfg.update(mlp_head_cfg)
        # set the input length and number of channels
        # last as they depend on the data
        cfg['input_length'] = L
        cfg['num_channels'] = C
        model = DeepFilteringRegressor(
            device=device,
            dtype=dtype,
            **cfg,
        )
    else:
        cfg = mlp_head_cfg.copy()
        cfg['input_length'] = L * C
        model = MLP(
            cfg['input_length'],
            hidden_units=cfg['hidden_units'],
            num_outputs=cfg['num_outputs'],
            use_activation=cfg['use_activation'],
            negative_slope=cfg['negative_slope'],
            device=device,
            dtype=dtype,
        )
    # save the configuration file
    config['model'] = cfg
    with open(expt_dir / 'config.json', 'w') as fid:
        json.dump(config, fid, indent=4)

    pars = [(_[0], _[1].numel()) for _ in model.named_parameters()]
    strlen = max(len(_[0]) for _ in pars)
    logger.info(model)
    logger.info('WEIGHTS')
    logger.info('=======')
    total = 0
    for i, (name, num) in enumerate(pars):
        total += num
        logger.info('[{:2d}] {} {} {:,}'.format(i + 1, name, '.' * (5 + strlen - len(name)), num))
    logger.info(f'Total number of parameters: {total:,}.')

    # optimizer parameters
    optimizer_name = config['optimizer']['name']
    optimizer_pars = config['optimizer'][optimizer_name]
    if optimizer_name in ('Adam', 'AdamW'):
        lr = optimizer_pars['lr']
        betas = optimizer_pars['betas'] if 'betas' in optimizer_pars else [0.9, 0.999]
        eps = optimizer_pars['eps'] if 'eps' in optimizer_pars else 1e-8
        weight_decay = optimizer_pars['weight_decay'] if 'weight_decay' in optimizer_pars else 1e-3
        if optimizer_name == 'Adam':
            optimizer = optim.Adam(model.parameters(), lr, betas, eps, weight_decay)
        else:
            optimizer = optim.AdamW(model.parameters(), lr, betas, eps, weight_decay)
    else:
        print(f"{progname}: unknown optimizer '{optimizer_name}'.")
        sys.exit(1)

    scheduler_name = config['scheduler']['name']
    n_epochs = config['n_epochs']
    if scheduler_name is not None:
        scheduler_pars = config['scheduler'][scheduler_name]
        if scheduler_name == 'plateau':
            scheduler_ctor = optim.lr_scheduler.ReduceLROnPlateau
            scheduler_kwargs = {
                'mode': scheduler_pars['mode'] if 'mode' in scheduler_pars else 'min',
                'factor': scheduler_pars['factor'] if 'factor' in scheduler_pars else 0.5,
                'patience': scheduler_pars['patience'] if 'patience' in scheduler_pars else 10,
            }
        elif scheduler_name == 'exponential':
            scheduler_ctor = optim.lr_scheduler.ExponentialLR
            lr_final = lr / (scheduler_pars['decay'] if 'decay' in scheduler_pars else 20)
            # choose gamma such that the learning rate after n_epochs is exactly lr_final
            gamma = (lr_final / lr) ** (1 / (n_epochs - 1))
            scheduler_kwargs = {'gamma': gamma}
            logger.info(f'Decay parameter of exponential learning rate: {gamma:g}')
        else:
            print(f"{progname}: unknown scheduler '{scheduer_name}'")
            sys.exit(1)
        scheduler = scheduler_ctor(optimizer, **scheduler_kwargs)
    else:
        scheduler = None

    loss_fun_name = config['loss_fun'].lower()
    if loss_fun_name == 'meanabsoluterelativeerror':
        loss_fun = MeanAbsoluteRelativeError()
    elif loss_fun_name == 'mse':
        loss_fun = nn.MSELoss()
    elif loss_fun_name in ('mae', 'l1'):
        loss_fun = nn.L1Loss()
    else:
        print("{}: unknown loss function '{}'.".format(progname, config['loss_fun']))
        sys.exit(1)

    result = train_model(
        model,
        data_loaders['train'],
        data_loaders['val'],
        checkpoint_path=checkpoint_path,
        loss_fn=loss_fun,
        epochs=n_epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        patience=config['patience'] if 'patience' in config else config['n_epochs'],
        model_config=cfg,
        device=device,
        logger=logger,
    )

    history = result['history']
    with open(expt_dir / 'history.pkl', 'wb') as fid:
        pickle.dump(history, fid)
    epoch = np.array([_['epoch'] for _ in history])
    val_loss = np.array([_['val_loss'] for _ in history])
    train_loss = np.array([_['train_loss'] for _ in history])
    learning_rate = np.array([_['lr'] for _ in history])

    fig, ax = plt.subplots(2, 1, figsize=(4, 4), sharex=True, layout='constrained')
    ax[0].plot(epoch[1:], train_loss[1:], 'k', lw=1, label='Train')
    ax[0].plot(epoch, val_loss, 'tab:red', lw=1, label='Validation')
    ax[0].set_ylabel('Loss')
    ax[0].legend(loc='upper right', frameon=False, fontsize=8)
    ax[0].set_yscale('log')
    ax[1].plot(epoch, learning_rate, 'k', lw=1)
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Learning rate')
    sns.despine()
    plt.savefig(expt_dir / 'history.pdf')

    # Reload the best model, i.e., the one with the lowest validation loss.
    # This call here is not strictly necessary, since `train_model` loads
    # the state dictionary of the best checkpoint at the end of the training procedure.
    best_model, ckpt = load_checkpoint(checkpoint_path, model=model, device=device)

    # Compute the test set loss in normalized units, for comparison with the
    # validation set loss computed during training
    X_test, y_test = data_loaders['test'].dataset.tensors
    best_model.eval()
    with torch.no_grad():
        y_test_pred = best_model(X_test)
        loss = loss_fun(y_test, y_test_pred)
    logger.info(f'Test set loss: {loss:g}')

    # Compute metrics on the test set in real units
    y_test = np.asarray(y_test, dtype=real)
    y_test_pred = np.asarray(y_test_pred, dtype=real)
    if 'y' in scalers:
        y_test = scalers['y'].inverse_transform(y_test)
        y_test_pred = scalers['y'].inverse_transform(y_test_pred)
    coeffs = np.array([_COEFFS[name] for name in measure_names])
    y_test /= coeffs
    y_test_pred /= coeffs
    metrics = regression_metrics(y_test, y_test_pred)
    df = pd.DataFrame(metrics, index=measure_names).T
    with open(expt_dir / 'metrics.json', 'w') as fid:
        fid.write(df.to_json(indent=4))

    if compare_lm:
        logger.info('Fitting a linear model to the data')
        # Fit a linear model and compute its test set loss in normalized units
        y_test_lm, y_test_lm_pred, lm = train_predict_linear_model(data_loaders)
        if loss_fun_name == 'meanabsoluterelativeerror':
            loss_lm = np.mean((y_test_lm - y_test_lm_pred).abs() / y_test_lm.abs())
        elif loss_fun_name == 'mse':
            loss_lm = np.mean((y_test_lm - y_test_lm_pred) ** 2)
        elif loss_fun_name in ('mae', 'l1'):
            loss_lm = np.mean((y_test_lm - y_test_lm_pred).abs())
        else:
            print("{}: unknown loss function '{}'.".format(progname, config['loss_fun']))
            sys.exit(1)
        logger.info(f'Test set loss of linear model: {loss_lm:g}')

        # Compute metrics on the test set in real units for the linear model
        if 'y' in scalers:
            y_test_lm = scalers['y'].inverse_transform(y_test_lm)
            y_test_lm_pred = scalers['y'].inverse_transform(y_test_lm_pred)
        y_test_lm /= coeffs
        y_test_lm_pred /= coeffs
        assert np.allclose(np.sort(y_test_lm.squeeze()), np.sort(y_test.squeeze()))
        metrics_lm = regression_metrics(y_test_lm, y_test_lm_pred)
        df_lm = pd.DataFrame(metrics_lm, index=measure_names).T
        with open(expt_dir / 'metrics_lm.json', 'w') as fid:
            fid.write(df_lm.to_json(indent=4))

        df_all = pd.concat([df, df_lm], keys=['CNN', 'LM'], names=['model', 'metric'])
        logger.info(str(df_all))
        with open(expt_dir / 'metrics_all.json', 'w') as fid:
            fid.write(df_all.to_json(indent=4))
    else:
        logger.info('Not fitting a linear model to the data.')

    fig, ax = plt.subplots(1, n_outputs, figsize=(3 * n_outputs, 2.5), layout='constrained')
    if n_outputs == 1:
        ax = [ax]
    for i, name in enumerate(measure_names):
        a = ax[i]
        lim = np.array([
            min(y_test[:,i].min(), y_test_pred[:,i].min()),
            min(y_test[:,i].max(), y_test_pred[:,i].max())])
        dy = lim[1] - lim[0]
        lim += np.array([-1, 1]) * dy * 0.05
        a.plot(lim, lim, color='tab:red', lw=2)
        a.scatter(y_test[:, i], y_test_pred[:, i], c='k', s=5)
        a.set_xlim(lim)
        a.set_ylim(lim)
        a.set_xlabel(r'{} [{}]'.format(_NAMES[name].capitalize(), _LATEX_UNITS[name]))
        a.set_ylabel(r'Predicted {} [{}]'.format(_NAMES[name], _LATEX_UNITS[name]))
        a.grid(which='major', axis='both', ls=':', lw=0.5, color=[.6,.6,.6])
    sns.despine()
    plt.savefig(expt_dir / 'predictions.pdf')

