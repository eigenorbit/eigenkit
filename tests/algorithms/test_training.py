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


def _uneven_regression_data(n_rows=106, seed=0):
    """Rows whose last 6 targets are far from the rest.

    In batches of 100, those 6 rows form the short final batch, so its loss is
    far from the loss of the first batch, and averaging the two batch losses
    with equal weights gives a value far from the loss on all the rows.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 4)).astype(np.float32)
    y = (X.sum(axis=1) * 5 + rng.normal(scale=3, size=n_rows)).astype(np.float32)
    y[-6:] += 40
    return X, y


def _uneven_classification_data(n_rows=106, seed=0):
    """As `_uneven_regression_data`, with the last 6 rows all in the rarer class."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 4)).astype(np.float32)
    y = (X[:, 0] > 0.8).astype(np.int64)
    y[-6:] = 1
    X[-6:] -= 3.0  # far on the side of class 0, so their loss is large
    return X, y


def _regression_case(loss_fn, model):
    X, y = _uneven_regression_data()
    return loss_fn, model, X, y, torch.float32


_UNEVEN_CASES = {
    "mse-mean": lambda: _regression_case(
        nn.MSELoss(), nn.Sequential(nn.Linear(4, 1), nn.Flatten(0))
    ),
    "mse-sum": lambda: _regression_case(
        nn.MSELoss(reduction="sum"), nn.Sequential(nn.Linear(4, 1), nn.Flatten(0))
    ),
    "mae-mean": lambda: _regression_case(
        nn.L1Loss(), nn.Sequential(nn.Linear(4, 1), nn.Flatten(0))
    ),
    "huber-sum": lambda: _regression_case(
        _make_regression_loss_fn("huber", 1.0, "sum"), nn.Linear(4, 1)
    ),
    "huber-mean": lambda: _regression_case(
        _make_regression_loss_fn("huber", 1.0, "mean"), nn.Linear(4, 1)
    ),
    "cross-entropy": lambda: (
        nn.CrossEntropyLoss(),
        nn.Linear(4, 2),
        *_uneven_classification_data(),
        torch.long,
    ),
}


def _make_regression_loss_fn(*args):
    from eigenkit.torch.estimators._training import make_regression_loss_fn

    return make_regression_loss_fn(*args)


@pytest.mark.parametrize("case", list(_UNEVEN_CASES))
def test_train_loop_epoch_loss_matches_full_set_with_uneven_last_batch(case):
    """106 rows in batches of 100: the 6-row batch must not count like a full one."""
    from eigenkit.torch.estimators._training import make_dataloader, train_loop

    torch.manual_seed(0)
    loss_fn, model, X, y, target_dtype = _UNEVEN_CASES[case]()

    def batches():
        return make_dataloader(
            X, y, batch_size=100, shuffle=False, target_dtype=target_dtype
        )

    # With lr=0 the weights never change, so the training loss of the epoch and
    # the validation loss are both the loss of one fixed model on all the rows.
    train_losses, validation_losses = train_loop(
        model,
        batches(),
        torch.optim.SGD(model.parameters(), lr=0.0),
        loss_fn,
        epochs=1,
        show_progress=False,
        validation_dataloader=batches(),
    )

    with torch.no_grad():
        expected = loss_fn(
            model(torch.as_tensor(X)), torch.as_tensor(y, dtype=target_dtype)
        ).item()
        batch_losses = [loss_fn(model(X_b), y_b).item() for X_b, y_b in batches()]
    # Guard: the data make the old equal-weight average clearly wrong.
    assert np.mean(batch_losses) != pytest.approx(expected, rel=0.05)
    assert validation_losses[-1] == pytest.approx(expected, rel=1e-5)
    assert train_losses[-1] == pytest.approx(expected, rel=1e-5)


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
