
from typing import Callable, Optional, Sequence, Union, Any

import math
import os
import time
from pathlib import Path
import joblib

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


IntOrSeq = Union[int, Sequence[int]]

__all__ = [
    "DepthwiseConvStack",
    "MLP",
    "DeepFilteringRegressor",
    "MeanAbsoluteRelativeError",
    "deep_filtering_predictor",
    "make_dataloaders",
    "train_model",
    "load_checkpoint",
]

##### DATA #####

_TORCH_TO_NUMPY_DTYPES = {
    torch.float: np.float32,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.int: np.int32,
    torch.int32: np.int32,
    torch.int64: np.int64,
}


def scale_per_dimension(scaler: StandardScaler, X: np.ndarray, fit: bool = False) -> np.ndarray:
    """
    Standardize an (N, M, L) array with one mean/std per dimension (M of them),
    computed over all trials and all time points.

    StandardScaler only handles 2D input, so the array is reshaped to (N*L, M),
    where each column is one dimension, scaled, and reshaped back to (N, M, L).
    """
    N, M, L = X.shape
    X2d = X.transpose(0, 2, 1).reshape(-1, M)
    X2d = scaler.fit_transform(X2d) if fit else scaler.transform(X2d)
    return X2d.reshape(N, L, M).transpose(0, 2, 1)


def to_tensor(
    a: np.ndarray,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float,
) -> torch.Tensor:
    """numpy -> contiguous tensor of type dtype (StandardScaler returns float64)."""
    return torch.from_numpy(
        np.ascontiguousarray(
            a,
            dtype=_TORCH_TO_NUMPY_DTYPES[dtype]
        ),
    ).to(device)


def make_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    batch_size: int = 64,
    scale_target: bool = False,
    random_state: Optional[int] = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float,
):
    """
    Split, normalize and wrap the data for training.

    Args:
        X:            array of shape (N, M, L).
        y:            array of shape (N, P), the parameter(s) to predict.
        val_size, test_size: fractions of the N trials. Set test_size=0 for no test set.
        batch_size:   batch size of all loaders.
        scale_target: also standardize y. Predictions must then be mapped back with
                      scalers["y"].inverse_transform. Do not combine it with a relative-error
                      loss, since standardized targets can be zero or negative.
        random_state: seed of the split.

    Returns:
        loaders:  dict with "train", "val" (and "test" if test_size > 0) DataLoaders.
        scalers:  dict with the fitted StandardScalers ("x", and "y" if scale_target).
    """
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 3 or len(X) != len(y):
        raise ValueError(f"Expected X of shape (N, M, L) and y of shape (N, P), got {X.shape} and {y.shape}")

    # 1) Split first, so the scalers never see validation/test data (no leakage).
    idx = np.arange(len(X))
    if test_size > 0:
        idx_trainval, idx_test = train_test_split(idx, test_size=test_size, random_state=random_state)
    else:
        idx_trainval, idx_test = idx, None
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_size / (1.0 - test_size), random_state=random_state
    )
    splits = {"train": idx_train, "val": idx_val}
    if idx_test is not None:
        splits["test"] = idx_test

    # 2) Fit the scalers on the training split only, then apply them to every split.
    x_scaler = StandardScaler()
    scale_per_dimension(x_scaler, X[idx_train], fit=True)
    scalers = {"x": x_scaler}
    if scale_target:
        scalers["y"] = StandardScaler().fit(y[idx_train])

    # 3) numpy -> tensors -> TensorDataset -> DataLoader.
    loaders = {}
    for name, ids in splits.items():
        xs = to_tensor(scale_per_dimension(x_scaler, X[ids]), device, dtype)
        ys = y[ids]
        if scale_target:
            ys = scalers["y"].transform(ys)
        dataset = TensorDataset(xs, to_tensor(ys, device, dtype))
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size if name == "train" else 4 * batch_size,
            shuffle=(name == "train"),  # only the training set is shuffled
            drop_last=False,
        )
    return loaders, scalers


##### MODEL #####

def _expand(value, n: int, name: str) -> list:
    """Turn a scalar (or None) into a per-layer list, or validate a sequence."""
    if value is None or isinstance(value, int):
        return [value] * n
    value = list(value)
    if len(value) != n:
        raise ValueError(f"{name} must be an int or a sequence of length {n}, got {len(value)}")
    return value


class DepthwiseConvStack(nn.Module):
    """
    Stack of P blocks, each made of:
        Conv1d (grouped, groups=M)  ->  MaxPool1d  ->  [LeakyReLU]

    The M input dimensions are processed by M independent convolutional towers:
    nothing is shared or mixed between dimensions. Within a dimension, layer i has
    `filters[i]` filters, which mix the filters of layer i-1 as in a regular CNN.
    With M = 1 this is just an ordinary 1D CNN.

    Input shape:  (N, M, L)
    Output shape: (N, M * filters[-1], L_out)

    Args:
        num_channels:   M, the number of dimensions of the time series.
        num_layers:     P, the number of blocks.
        kernel_size:    Conv1d kernel size (int, or one value per layer).
        stride:         Conv1d stride (int, or one value per layer).
        pool_size:      MaxPool1d window size (int, or one value per layer).
        pool_stride:    MaxPool1d stride (int, one per layer, or None -> equal to pool_size).
        filters:        Filters per dimension in each layer (int, or one value per layer).
        dilation:       Conv1d dilation (int, or one value per layer).
        padding:        Conv1d zero padding (int, or one value per layer). 0 means "valid".
        use_activation: Whether to apply LeakyReLU after each pooling layer.
        negative_slope: Negative slope of the LeakyReLU (0.0 gives a plain ReLU).
        bias:           Whether the convolutions have a bias term.
    """

    def __init__(
        self,
        num_channels: int,
        num_layers: int,
        kernel_size: IntOrSeq = 3,
        stride: IntOrSeq = 1,
        pool_size: IntOrSeq = 2,
        pool_stride: Optional[IntOrSeq] = None,
        filters: IntOrSeq = 1,
        dilation: IntOrSeq = 1,
        padding: IntOrSeq = 0,
        use_activation: bool = True,
        negative_slope: float = 0.01,
        bias: bool = True,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.num_channels = num_channels
        self.num_layers = num_layers
        self.kernel_sizes = _expand(kernel_size, num_layers, "kernel_size")
        self.strides = _expand(stride, num_layers, "stride")
        self.pool_sizes = _expand(pool_size, num_layers, "pool_size")
        self.pool_strides = _expand(pool_stride, num_layers, "pool_stride")
        self.filters = _expand(filters, num_layers, "filters")
        self.dilations = _expand(dilation, num_layers, "dilation")
        self.paddings = _expand(padding, num_layers, "padding")

        layers = []
        in_filters = 1  # one raw signal per dimension
        for i in range(num_layers):
            out_filters = self.filters[i]
            layers.append(
                nn.Conv1d(
                    in_channels=num_channels * in_filters,
                    out_channels=num_channels * out_filters,
                    kernel_size=self.kernel_sizes[i],
                    stride=self.strides[i],
                    padding=self.paddings[i],
                    dilation=self.dilations[i],
                    groups=num_channels,  # keeps each dimension independent
                    bias=bias,
                    device=device,
                    dtype=dtype
                )
            )
            layers.append(nn.MaxPool1d(kernel_size=self.pool_sizes[i], stride=self.pool_strides[i]))
            if use_activation:
                # LeakyReLU is monotonic, so it commutes with max pooling;
                # applying it after pooling just means fewer elements to process.
                layers.append(nn.LeakyReLU(negative_slope))
            in_filters = out_filters

        self.out_channels = num_channels * in_filters
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def output_length(self, input_length: int) -> int:
        """Length of the time axis after the whole stack, for a given input length."""
        length = input_length
        for i in range(self.num_layers):
            k, s, d, pad = self.kernel_sizes[i], self.strides[i], self.dilations[i], self.paddings[i]
            p = self.pool_sizes[i]
            ps = self.pool_strides[i] if self.pool_strides[i] is not None else p
            length = (length + 2 * pad - d * (k - 1) - 1) // s + 1  # conv
            length = (length - p) // ps + 1  # max pool
            if length < 1:
                raise ValueError(
                    f"input_length={input_length} is too short: the time axis vanishes at layer {i + 1}"
                )
        return length


class MLP(nn.Module):
    """
    A simple multi-layer perceptron to be used as a head in DeepFilteringRegressor or
    by itself as a baseline for the performance of more complicated models.
    """
    def __init__(
        self,
        in_features: int,
        hidden_units: Sequence[int] = (64,),
        num_outputs: int = 1,
        use_activation: bool = True,
        negative_slope: float = 0.01,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float,
    ):
        super().__init__()
        layers = [nn.Flatten()]
        for units in hidden_units:
            layers.append(nn.Linear(in_features, units, device=device, dtype=dtype))
            if use_activation:
                layers.append(nn.LeakyReLU(negative_slope))
            in_features = units
        layers.append(nn.Linear(in_features, num_outputs, device=device, dtype=dtype))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepFilteringRegressor(nn.Module):
    """
    DepthwiseConvStack followed by a stack of Linear layers, ending in a single
    output. Mirrors the "predictor" network of George & Huerta (2018), Phys. Rev. D
    97, 044039, generalized to M independent input dimensions.

        (N, M, L) -> conv stack -> flatten -> [Linear -> LeakyReLU] * H -> Linear

    Output shape: (N, num_outputs); note that this is (N, 1) by default, not (N,).

    Args:
        num_channels:   M, the number of dimensions of the time series.
        input_length:   L, length of the time axis (needed to size the first Linear layer).
        num_layers:     P, number of conv blocks.
        hidden_units:   Units of each hidden Linear layer (a sequence, possibly empty).
        num_outputs:    Units of the final Linear layer (1 -> a single scalar parameter).
        use_activation, negative_slope:
                        Apply to both the conv blocks and the hidden Linear layers.
                        The final Linear layer never has an activation.
        Remaining arguments are forwarded to DepthwiseConvStack.
    """

    def __init__(
        self,
        num_channels: int,
        input_length: int,
        num_layers: int,
        hidden_units: Sequence[int] = (64,),
        num_outputs: int = 1,
        kernel_size: IntOrSeq = 3,
        stride: IntOrSeq = 1,
        pool_size: IntOrSeq = 2,
        pool_stride: Optional[IntOrSeq] = None,
        filters: IntOrSeq = 1,
        dilation: IntOrSeq = 1,
        padding: IntOrSeq = 0,
        use_activation: bool = True,
        negative_slope: float = 0.01,
        bias: bool = True,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float,
    ):
        super().__init__()
        self.features = DepthwiseConvStack(
            num_channels=num_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            stride=stride,
            pool_size=pool_size,
            pool_stride=pool_stride,
            filters=filters,
            dilation=dilation,
            padding=padding,
            use_activation=use_activation,
            negative_slope=negative_slope,
            bias=bias,
            device=device,
            dtype=dtype
        )
        self.flat_features = self.features.out_channels * self.features.output_length(input_length)
        self.head = MLP(
            self.flat_features,
            hidden_units=hidden_units,
            num_outputs=num_outputs,
            use_activation=use_activation,
            negative_slope=negative_slope,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# Hyperparameters of the two predictor networks in the paper (Figs. 5 and 6).
# Both use valid (unpadded) convolutions, conv stride 1, and max pooling with
# window 4 and stride 4, on inputs of length 8192.
_PAPER_CONFIGS = {
    "shallow": dict(  # Fig. 5: 3 conv layers + 2 Linear layers (~2 MB)
        num_layers=3,
        filters=[16, 32, 64],
        kernel_size=[16, 8, 8],
        dilation=[1, 4, 4],
        hidden_units=[64],
    ),
    "deeper": dict(  # Fig. 6: 4 conv layers + 3 Linear layers (~23 MB)
        num_layers=4,
        filters=[64, 128, 256, 512],
        kernel_size=[16, 16, 16, 32],
        dilation=[1, 2, 2, 2],
        hidden_units=[128, 64],
    ),
}


def deep_filtering_predictor(
    variant: str = "shallow",
    num_channels: int = 1,
    input_length: int = 8192,
    num_outputs: int = 1,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float,
    **overrides,
) -> DeepFilteringRegressor:
    """Build one of the paper's predictor architectures ("shallow" or "deeper").

    Any keyword in `overrides` (e.g. negative_slope=0.0 for a plain ReLU, as in the
    paper) replaces the corresponding preset value.
    """
    if variant not in _PAPER_CONFIGS:
        raise ValueError(f"variant must be one of {list(_PAPER_CONFIGS)}")
    cfg = dict(_PAPER_CONFIGS[variant], pool_size=4, stride=1, padding=0)
    cfg.update(overrides)
    return DeepFilteringRegressor(
        num_channels=num_channels,
        input_length=input_length,
        num_outputs=num_outputs,
        device=device,
        dtype=dtype,
        **cfg
    )


##### TRAINING #####

class MeanAbsoluteRelativeError(nn.Module):
    """mean(|pred - target| / |target|). Targets must be bounded away from zero."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return ((pred - target).abs() / target.abs().clamp_min(self.eps)).mean()


def _run_epoch(model, loader, loss_fn, device, optimizer=None, grad_clip=None) -> float:
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            pred = model(x)
            y = y.to(device=device, dtype=pred.dtype, non_blocking=True).reshape(pred.shape)
            loss = loss_fn(pred, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}); check the data and the learning rate.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            batch_size = x.shape[0]
            total += loss.item() * batch_size
            count += batch_size
    return total / count


def _save_checkpoint(path, state_dict, epoch, val_loss, model_config, history) -> None:
    """Write the checkpoint atomically, so an interrupted run never leaves a corrupt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model_state_dict": state_dict,
            "epoch": epoch,
            "val_loss": val_loss,
            "model_config": model_config,
            "history": history,
        },
        tmp,
    )
    os.replace(tmp, path)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    checkpoint_path: str = "best_model.pt",
    loss_fn: Optional[Callable] = None,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    grad_clip: Optional[float] = None,
    patience: Optional[int] = None,
    min_delta: float = 0.0,
    model_config: Optional[dict] = None,
    device: Optional[str] = None,
    logger: Optional[Any] = None,
    verbose: bool = True,
) -> dict:
    """
    Train `model` and keep the weights with the lowest validation loss.

    Whenever the validation loss improves, a checkpoint is written to `checkpoint_path`.
    When training ends, the best weights are loaded back into `model`.

    Args:
        model:           e.g. a DeepFilteringRegressor.
        train_loader:    yields (x, y) with x: (B, M, L) and y: (B,) or (B, 1).
        val_loader:      same format; used to select the best model.
        checkpoint_path: where the best model is saved.
        loss_fn:         defaults to nn.MSELoss(). MeanAbsoluteRelativeError() is also provided.
        epochs:          maximum number of epochs.
        lr, weight_decay: Adam settings (the paper uses Adam with lr=1e-3). Ignored if
                         `optimizer` is given.
        optimizer:       a ready-made optimizer, overriding the Adam defaults.
        scheduler:       optional LR scheduler. ReduceLROnPlateau is stepped with the
                         validation loss, any other scheduler is stepped once per epoch.
        grad_clip:       max gradient norm, or None for no clipping.
        patience:        stop if the validation loss has not improved for this many
                         epochs (None disables early stopping).
        min_delta:       minimum decrease of the validation loss that counts as an improvement.
        model_config:    keyword arguments needed to rebuild the model (e.g. the kwargs of
                         DeepFilteringRegressor). Stored in the checkpoint so that
                         `load_checkpoint` can recreate the model without you re-typing them.
                         It must contain only plain Python types (ints, lists, bools, ...).
        logger           Logging object to print to. If not provided, sys.stdout is used
        device:          "cuda", "cpu", ... (default: cuda if available, else cpu).

    Returns:
        dict with "history" (per-epoch train/val loss and lr), "best_epoch",
        "best_val_loss" and "checkpoint_path".
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    loss_fn = loss_fn if loss_fn is not None else nn.MSELoss()
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    print_fun = logger.info if logger is not None else print

    history = []
    best_val, best_epoch, best_state = math.inf, 0, None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = _run_epoch(model, train_loader, loss_fn, device, optimizer, grad_clip)
        val_loss = _run_epoch(model, val_loader, loss_fn, device)
        current_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": current_lr})

        improved = val_loss < best_val - min_delta
        if improved:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            _save_checkpoint(checkpoint_path, best_state, epoch, val_loss, model_config, history)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        if verbose:
            print_fun(
                f"epoch {epoch:4d}/{epochs}  train {train_loss:.5f}  val {val_loss:.5f}  "
                f"lr {current_lr:.2e}  {time.time() - t0:.1f}s" + ("  *" if improved else "")
            )

        if patience is not None and epochs_without_improvement >= patience:
            if verbose:
                print_fun(f"Early stopping: no improvement for {patience} epochs.")
            break

    # The checkpoint written at the best epoch holds an older copy of `history`;
    # refresh it so that it contains the full training curve.
    if best_state is not None:
        _save_checkpoint(checkpoint_path, best_state, best_epoch, best_val, model_config, history)
        model.load_state_dict(best_state)

    if verbose:
        print_fun(f"Best validation loss {best_val:.5f} at epoch {best_epoch}; saved to {checkpoint_path}")

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "checkpoint_path": str(checkpoint_path),
    }


def load_checkpoint(path: str, model: Optional[nn.Module] = None, device: str = "cpu"):
    """
    Load a checkpoint written by `train_model`.

    If `model` is given, the weights are loaded into it. Otherwise the model is
    rebuilt as DeepFilteringRegressor(**checkpoint["model_config"]), which requires
    `model_config` to have been passed to `train_model`.

    Returns (model in eval mode, checkpoint dict).
    """
    ckpt = torch.load(path, map_location=device)
    if model is None:
        if ckpt.get("model_config") is None:
            raise ValueError("The checkpoint has no model_config; pass an already-built `model`.")
        model = DeepFilteringRegressor(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt



if __name__ == "__main__":
    import sys

    progname = Path(sys.argv[0]).name
    available_tests = ("model", "data", "train")
    test = "model"
    if len(sys.argv) > 1:
        if sys.argv[1] in ("-h", "--help"):
            print("usage: {} [-h | --help] [{}]".format(
                progname,
                " | ".join(available_tests),
            ))
            sys.exit(0)
        test = sys.argv[1]
        if test not in available_tests:
            print("{}: '{}': unknown test. Available options are '{}'.".format(
                progname,
                test,
                "', '".join(available_tests),
            ))
            sys.exit(1)

    if test == "model":
        # Paper architectures, single time series of 8192 samples (1 s at 8192 Hz)
        for variant in ("shallow", "deeper"):
            model = deep_filtering_predictor(variant)
            y = model(torch.randn(4, 1, 8192))
            n_params = sum(p.numel() for p in model.parameters())
            print(f"{variant:8s} flatten={model.flat_features:5d}  out={tuple(y.shape)}  params={n_params:,}")

        # Multi-dimensional data: each of the M=5 dimensions gets its own conv tower
        N, M, L = 8, 5, 8192
        model = deep_filtering_predictor("shallow", num_channels=M, input_length=L)
        print(model(torch.randn(N, M, L)).shape)

        # Fully custom model
        model = DeepFilteringRegressor(
            num_channels=M, input_length=1000, num_layers=3,
            kernel_size=[11, 7, 3], pool_size=[4, 2, 2], filters=[4, 8, 8], padding=[5, 3, 1],
            hidden_units=[128, 32],
        )
        print(model(torch.randn(N, M, 1000)).shape)
    elif test == "data":
        # Fake data with layout: N trials, M dimensions, L time samples
        N, M, L = 1000, 5, 1024
        rng = np.random.default_rng(0)
        X = rng.normal(loc=[[3.0], [-1.0], [0.0], [10.0], [0.5]], scale=[[2.0], [0.1], [1.0], [5.0], [1.0]], size=(N, M, L))
        y = rng.uniform(5, 25, size=N)

        loaders, scalers = make_dataloaders(X, y, batch_size=64)
        xb, yb = next(iter(loaders["train"]))
        print({k: len(v.dataset) for k, v in loaders.items()}, tuple(xb.shape), tuple(yb.shape), xb.dtype)

        # Save the scaler: new data must be normalized with the *training* statistics
        joblib.dump(scalers["x"], "x_scaler.joblib")
        x_scaler = joblib.load("x_scaler.joblib")
        X_new = to_tensor(scale_per_dimension(x_scaler, X[:10]))

        # To plug the loaders into the training loop:
        #   model = DeepFilteringRegressor(num_channels=M, input_length=L, num_layers=3, ...)
        #   train_model(model, loaders["train"], loaders["val"], checkpoint_path="best_model.pt")
    elif test == "train":
        from torch.utils.data import random_split

        torch.manual_seed(0)
        dtype = torch.float
        device = "cpu"

        # Toy problem: recover the frequency of a noisy sinusoid observed in M=2 dimensions.
        N, M, L = 3000, 2, 1024
        freq = torch.empty(N, dtype=dtype, device=device).uniform_(5.0, 25.0)  # target parameter (Hz)
        t = torch.arange(L, dtype=dtype, device=device) / L  # 1 second
        phase = torch.rand(N, M, 1, dtype=dtype, device=device) * 2 * math.pi
        x = torch.sin(2 * math.pi * freq.view(N, 1, 1) * t + phase) + \
            1.0 * torch.randn(N, M, L, dtype=dtype, device=device)
        x = (x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True)  # standardize each series

        dataset = TensorDataset(x, freq)
        train_set, val_set = random_split(dataset, [2400, 600], generator=torch.Generator().manual_seed(0))
        train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=256)

        config = dict(
            num_channels=M, input_length=L, num_layers=2,
            kernel_size=[16, 8], pool_size=4, filters=[8, 16],
            hidden_units=[32],
        )
        model = DeepFilteringRegressor(**config)

        result = train_model(
            model, train_loader, val_loader,
            checkpoint_path="checkpoints/best_model.pt",
            loss_fn=MeanAbsoluteRelativeError(),
            epochs=10, lr=1e-3, patience=8,
            model_config=config,
            device=device,
        )

        # Reload the best model from disk, rebuilding it from the stored config
        best_model, ckpt = load_checkpoint("checkpoints/best_model.pt")
        print("Reloaded model from epoch", ckpt["epoch"], "with val loss", round(ckpt["val_loss"], 5))
        with torch.no_grad():
            print(best_model(x[:3]).squeeze(-1), freq[:3])
