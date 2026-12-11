import warnings

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader


def test_make_dataloader_classification():
    from eigenkit.torch.estimators._training import make_dataloader

    X = np.random.randn(20, 4).astype(np.float32)
    y = np.array([0, 1] * 10)
    dl = make_dataloader(X, y, batch_size=8)
    assert isinstance(dl, DataLoader)
    X_b, y_b = next(iter(dl))
    assert X_b.dtype == torch.float32
    assert y_b.dtype == torch.long


def test_make_dataloader_regression():
    from eigenkit.torch.estimators._training import make_dataloader

    X = np.random.randn(20, 4).astype(np.float32)
    y = np.random.randn(20).astype(np.float32)
    dl = make_dataloader(X, y, batch_size=8, target_dtype=torch.float32)
    _, y_b = next(iter(dl))
    assert y_b.dtype == torch.float32


def test_train_loop_returns_losses():
    from eigenkit.torch.estimators._training import make_dataloader, train_loop

    model = nn.Linear(4, 2)
    X = np.random.randn(20, 4).astype(np.float32)
    y = np.array([0, 1] * 10)
    dl = make_dataloader(X, y, batch_size=8)
    train_losses, validation_losses = train_loop(
        model,
        dl,
        torch.optim.SGD(model.parameters(), lr=0.01),
        nn.CrossEntropyLoss(),
        epochs=3,
    )
    assert len(train_losses) == 3
    assert validation_losses == []
    assert all(isinstance(loss, float) for loss in train_losses)


def test_train_loop_appends_validation_losses():
    from eigenkit.torch.estimators._training import make_dataloader, train_loop

    model = nn.Linear(4, 2)
    X = np.random.randn(20, 4).astype(np.float32)
    y = np.array([0, 1] * 10)
    train_dl = make_dataloader(X, y, batch_size=8)
    val_dl = make_dataloader(X[:6], y[:6], batch_size=3, shuffle=False)

    train_losses, validation_losses = train_loop(
        model,
        train_dl,
        torch.optim.SGD(model.parameters(), lr=0.01),
        nn.CrossEntropyLoss(),
        epochs=3,
        show_progress=False,
        validation_dataloader=val_dl,
    )

    assert len(train_losses) == 3
    assert len(validation_losses) == 3
    assert all(isinstance(loss, float) for loss in validation_losses)


def test_train_loop_progress_prints_validation_loss(monkeypatch, capsys):
    import eigenkit.torch.estimators._training as training
    from eigenkit.torch.estimators._training import make_dataloader, train_loop

    monkeypatch.setattr(training, "tqdm", None)
    model = nn.Linear(4, 2)
    X = np.random.randn(20, 4).astype(np.float32)
    y = np.array([0, 1] * 10)
    train_dl = make_dataloader(X, y, batch_size=8)
    val_dl = make_dataloader(X[:6], y[:6], batch_size=3, shuffle=False)

    train_loop(
        model,
        train_dl,
        torch.optim.SGD(model.parameters(), lr=0.01),
        nn.CrossEntropyLoss(),
        epochs=1,
        show_progress=True,
        validation_dataloader=val_dl,
    )

    assert "val_loss=" in capsys.readouterr().out


_N_ROWS = 106  # in batches of 100: a full batch, then a short one of 6 rows


def _fixed_linear(weight, bias):
    """An `nn.Linear` with the given weights, so no test depends on a seed."""
    weight = torch.tensor(weight, dtype=torch.float32)
    layer = nn.Linear(weight.shape[1], weight.shape[0])
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    return layer


def _inputs():
    return np.random.default_rng(0).normal(size=(_N_ROWS, 4)).astype(np.float32)


def _regression_case(loss_fn, flatten=True):
    """The model predicts `5 * X.sum(axis=1)`, the target of every row but the
    last 6, which are 40 above it. So the 6-row batch has a large loss and the
    100-row batch a loss of zero, by construction."""
    X = _inputs()
    y = 5 * X.sum(axis=1)
    y[-6:] += 40
    model = _fixed_linear([[5.0, 5.0, 5.0, 5.0]], [0.0])
    if flatten:
        model = nn.Sequential(model, nn.Flatten(0))
    return loss_fn, model, X, y.astype(np.float32), torch.float32


def _cross_entropy_case():
    """The logit of class 1 grows with `X[:, 0]` and the labels follow it,
    except the last 6 rows: labelled 1 with `X[:, 0]` far below zero, they are
    misclassified by construction and have a large loss."""
    X = _inputs()
    y = (X[:, 0] > 0).astype(np.int64)
    X[-6:, 0] = -3.0
    y[-6:] = 1
    model = _fixed_linear([[0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], [0.0, 0.0])
    return nn.CrossEntropyLoss(), model, X, y, torch.long


def _kl_batchmean_case():
    """The model gives class 2 a low probability on every row; the target is
    class 0 except on the last 6 rows, where it is class 2."""
    X = _inputs()
    y = np.zeros((_N_ROWS, 3), dtype=np.float32)
    y[:, 0] = 1.0
    y[-6:] = [0.0, 0.0, 1.0]
    model = nn.Sequential(
        _fixed_linear(np.zeros((3, 4)).tolist(), [0.0, 0.0, -5.0]),
        nn.LogSoftmax(dim=1),
    )
    return nn.KLDivLoss(reduction="batchmean"), model, X, y, torch.float32


def _make_regression_loss_fn(*args):
    from eigenkit.torch.estimators._training import make_regression_loss_fn

    return make_regression_loss_fn(*args)


_UNEVEN_CASES = {
    "mse-mean": lambda: _regression_case(nn.MSELoss()),
    "mse-sum": lambda: _regression_case(nn.MSELoss(reduction="sum")),
    "mae-mean": lambda: _regression_case(nn.L1Loss()),
    "huber-mean": lambda: _regression_case(
        _make_regression_loss_fn("huber", 1.0, "mean"), flatten=False
    ),
    "huber-sum": lambda: _regression_case(
        _make_regression_loss_fn("huber", 1.0, "sum"), flatten=False
    ),
    "cross-entropy": _cross_entropy_case,
    "kl-batchmean": _kl_batchmean_case,
}


def _epoch_losses(loss_fn, model, batches, validation_batches):
    from eigenkit.torch.estimators._training import train_loop

    # With lr=0 the weights never change, so the training loss of the epoch and
    # the validation loss are both the loss of one fixed model on all the rows.
    return train_loop(
        model,
        batches,
        torch.optim.SGD(model.parameters(), lr=0.0),
        loss_fn,
        epochs=1,
        show_progress=False,
        validation_dataloader=validation_batches,
    )


@pytest.mark.parametrize("case", list(_UNEVEN_CASES))
def test_train_loop_epoch_loss_is_the_full_set_loss_per_row(case):
    """106 rows in batches of 100: the 6-row batch must not count like a full one.

    With a mean reduction the loss of an epoch is the loss on all the rows; with
    `"sum"` it is that total divided by the number of rows, so that the training
    and validation histories are per row whatever the size of each set.
    """
    from eigenkit.torch.estimators._training import make_dataloader

    loss_fn, model, X, y, target_dtype = _UNEVEN_CASES[case]()

    def batches():
        return make_dataloader(
            X, y, batch_size=100, shuffle=False, target_dtype=target_dtype
        )

    train_losses, validation_losses = _epoch_losses(loss_fn, model, batches(), batches())

    with torch.no_grad():
        expected = loss_fn(
            model(torch.as_tensor(X)), torch.as_tensor(y, dtype=target_dtype)
        ).item()
        batch_losses = [loss_fn(model(X_b), y_b).item() for X_b, y_b in batches()]
    if loss_fn.reduction == "sum":
        expected /= _N_ROWS
        batch_losses = [loss / n for loss, n in zip(batch_losses, (100, 6))]
    # Guard: the old average of the batch losses with equal weights is far off.
    assert np.mean(batch_losses) != pytest.approx(expected, rel=0.5)
    assert validation_losses[-1] == pytest.approx(expected, rel=1e-5)
    assert train_losses[-1] == pytest.approx(expected, rel=1e-5)


def test_train_loop_sum_losses_are_per_row_whatever_the_set_size():
    """A larger training set must not make the summed training loss larger."""
    from eigenkit.torch.estimators._training import make_dataloader

    loss_fn, model, X, y, dtype = _regression_case(nn.MSELoss(reduction="sum"))
    X, y = X[:100], y[:100] + 3.0  # every row 3 off: a squared error of 9
    train = make_dataloader(
        np.tile(X, (3, 1)),
        np.tile(y, 3),
        batch_size=32,
        shuffle=False,
        target_dtype=dtype,
    )
    validation = make_dataloader(X, y, batch_size=32, shuffle=False, target_dtype=dtype)

    train_losses, validation_losses = _epoch_losses(loss_fn, model, train, validation)

    assert train_losses[-1] == pytest.approx(9.0, rel=1e-4)
    assert validation_losses[-1] == pytest.approx(9.0, rel=1e-4)


def test_train_loop_skips_empty_batches_and_rejects_an_epoch_without_rows():
    loss_fn, model, X, y, _ = _regression_case(nn.MSELoss())
    X_t, y_t = torch.as_tensor(X), torch.as_tensor(y)
    empty = (X_t[:0], y_t[:0])
    with_empty = [(X_t[:100], y_t[:100]), empty, (X_t[100:], y_t[100:])]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the mean of an empty batch is NaN
        train_losses, validation_losses = _epoch_losses(
            loss_fn, model, with_empty, with_empty
        )
        with torch.no_grad():
            expected = loss_fn(model(X_t), y_t).item()
        assert train_losses[-1] == pytest.approx(expected, rel=1e-5)
        assert validation_losses[-1] == pytest.approx(expected, rel=1e-5)

        with pytest.raises(ValueError, match="No batches were processed in train_loop"):
            _epoch_losses(loss_fn, model, [empty], None)
        with pytest.raises(ValueError, match="No batches were processed in validation"):
            _epoch_losses(loss_fn, model, with_empty, [empty])


def test_train_loop_rejects_loss_without_scalar_reduction():
    from eigenkit.torch.estimators._training import make_dataloader, train_loop

    model = nn.Linear(4, 2)
    X = np.random.randn(20, 4).astype(np.float32)
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="reduction"):
        train_loop(
            model,
            make_dataloader(X, y, batch_size=8),
            torch.optim.SGD(model.parameters(), lr=0.01),
            nn.CrossEntropyLoss(reduction="none"),
            epochs=1,
            show_progress=False,
        )


def test_predict_loop_shape():
    from eigenkit.torch.estimators._training import predict_loop

    model = nn.Linear(4, 2)
    X_t = torch.randn(15, 4)
    out = predict_loop(model, X_t, batch_size=8)
    assert out.shape == (15, 2)
