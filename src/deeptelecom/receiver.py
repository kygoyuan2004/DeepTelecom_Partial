"""Per-tone QPSK reception on the native joint grid. Estimation and scoring are separate."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.linalg import hadamard
from scipy.special import ndtr

from .base import Strict
from .config import Name

# Natural binary labels follow increasing phase, not a Gray sequence.
CONSTELLATION = np.exp(1j * (np.pi / 4 + np.arange(4) * np.pi / 2))
BIT_DISTANCE = np.array([0, 1, 1, 2], np.uint8)
RCOND = 1e-10
ENUMERATION_LIMIT = 8_388_608


class ReceiverConfig(Strict):
    schema_id: Literal["deeptelecom-receiver-v1"] = "deeptelecom-receiver-v1"
    tx: Name
    rx: Name
    method: Literal["siso", "zf", "mmse"] = "mmse"
    csi: Literal["perfect", "ls"] = "perfect"


def _adjoint(a):
    return a.conj().swapaxes(-1, -2)


def hard_decision(x):
    """Quadrants 0,1,2,3 correspond to (++),(-+),(--),(+-). A tie chooses plus."""
    v = np.asarray(x)
    if v.dtype.kind != "c" or not np.isfinite(v).all():
        raise ValueError("finite complex estimates required")
    negative_real = v.real < 0
    negative_imag = v.imag < 0
    return 2 * negative_imag.astype(np.uint8) + (negative_real ^ negative_imag).astype(np.uint8)


def pilot_channel(pilot_rx, streams):
    """Estimate the power-weighted channel from the known orthogonal preamble only."""
    y = np.asarray(pilot_rx)
    if (
        y.ndim < 2
        or y.dtype.kind != "c"
        or not np.isfinite(y).all()
        or type(streams) is not int
        or streams < 1
    ):
        raise ValueError("invalid complex pilot data")
    p = y.shape[-1]
    if p < streams or p > 64 or p & (p - 1):
        raise ValueError("orthogonal pilots need a power of two covering all streams")
    # Match the exact symbols for labels zero and two in joint._grid.
    a = CONSTELLATION[np.where(hadamard(p)[:streams] == 1, 0, 2)]
    return y @ a.conj().T / p


def _rank(channel):
    if channel.shape[-2] < channel.shape[-1]:
        raise ValueError("fewer receive ports than required streams")
    sv = np.linalg.svd(channel, compute_uv=False)
    if np.any(sv[..., -1] <= RCOND * sv[..., 0]):
        raise ValueError("zero link or rank-deficient channel on at least one tone")
    return sv[..., 0] / sv[..., -1]


def _condition(h, target, method, noise_mw):
    # ZF nulls all other BS streams. MMSE treats the others as random interferers.
    if method == "zf" or (method == "mmse" and noise_mw == 0):
        return _rank(h)
    return _rank(h[..., target])


def equalize(
    observed, *, streams, tx_ports, tx_index, pilots, noise_mw, method, perfect_channel=None
):
    """Filter [..., rx_port, symbol] samples. Omit perfect_channel to use pilot LS.

    The frontend never accepts transmitted data, labels or realized noise samples.
    Channel columns are ordered by BS then TX port, already scaled to sqrt(mW).
    """
    y = np.asarray(observed)
    if (
        y.ndim < 2
        or not y.size
        or y.dtype.kind != "c"
        or not np.isfinite(y).all()
        or type(noise_mw) not in (int, float)
        or not np.isfinite(noise_mw)
        or noise_mw < 0
        or any(type(k) is not int for k in (streams, tx_ports, tx_index, pilots))
        or tx_ports < 1
        or streams < 1
        or streams % tx_ports
        or not 0 <= tx_index < streams // tx_ports
        or not 0 <= pilots < y.shape[-1]
        or (pilots and (pilots & (pilots - 1) or pilots < streams or pilots > 64))
        or method not in ("siso", "zf", "mmse")
    ):
        raise ValueError("invalid receive dimensions, noise or method")
    if method == "siso" and (tx_ports != 1 or y.shape[-2] != 1):
        raise ValueError("SISO requires one desired transmit port and one receive port")
    if perfect_channel is None:
        if not pilots:
            raise ValueError("LS requires native pilots")
        h = pilot_channel(y[..., :pilots], streams)
    else:
        h = np.asarray(perfect_channel)
    if h.shape != (*y.shape[:-1], streams) or h.dtype.kind != "c" or not np.isfinite(h).all():
        raise ValueError("inconsistent channel estimate")
    target = slice(tx_index * tx_ports, (tx_index + 1) * tx_ports)
    condition = _condition(h, target, method, noise_mw)
    if method == "siso":
        w = 1 / h[..., target]
    else:
        # SVD avoids squaring the condition number of a nearly collinear array.
        u, s, vh = np.linalg.svd(h, full_matrices=False)
        gain = s / (s**2 + noise_mw) if method == "mmse" and noise_mw > 0 else 1 / s
        w = (_adjoint(vh)[..., target, :] * gain[..., None, :]) @ _adjoint(u)
    estimate = w @ y[..., pilots:]
    return dict(
        estimate=estimate,
        decision=hard_decision(estimate),
        combiner=w,
        estimated_effective_sqrt_mw=h,
        condition=condition,
    )


def _theory(transfer, noise, indices):
    """Conditional SER and natural-bit BER, integrating every independent QPSK interferer."""
    k = transfer.shape[-1]
    if k > 6 or noise.size * 4**k > ENUMERATION_LIMIT:
        return {}
    labels = (np.arange(4**k)[:, None] // (4 ** np.arange(k))) % 4
    states = CONSTELLATION[labels]
    truth = states[:, indices].T
    width = len(indices)
    matrices = transfer.reshape(-1, width, k)
    variance = noise.reshape(-1, width)
    ser = np.empty(variance.shape)
    ber = np.empty_like(ser)
    chunk = max(1, 131072 // truth.size)
    for start in range(0, len(matrices), chunk):
        group = slice(start, start + chunk)
        means = matrices[group] @ states.T
        sigma = np.sqrt(variance[group, :, None] / 2)
        # Condition on transmitted labels, including actual LS phase and gain error.
        flip = []
        for component, ref in ((means.real, truth.real), (means.imag, truth.imag)):
            if np.any(sigma <= 0):
                if np.any(sigma > 0):
                    raise ValueError("invalid output variance")
                p = ((component < 0) != (ref < 0)).astype(float)
            else:
                p = ndtr(-component * np.sign(ref) / sigma)
            flip.append(p)
        a, b = flip
        ser[group] = np.mean(a + b - a * b, axis=-1)
        # A horizontal, vertical or double sign flip costs 1, 2 or 1 bits respectively.
        ber[group] = np.mean(0.5 * a + b - a * b, axis=-1)
    return dict(theory_ser=ser.reshape(noise.shape), theory_ber=ber.reshape(noise.shape))


def _ratio_db(power, denominator):
    if denominator <= 0 or power <= 0:
        return None
    return float(10 * np.log10(power / denominator))


def _score(result, truth, actual_channel, target, noise_mw):
    """Only the evaluator sees data labels and true physical transfer coefficients."""
    estimate = result["estimate"]
    decisions = result["decision"]
    w = result["combiner"]
    if truth.shape != estimate.shape or truth.dtype != np.uint8 or np.any(truth >= 4):
        raise ValueError("unexpected QPSK label tensor")
    error = abs(estimate - CONSTELLATION[truth]) ** 2
    symbol_errors = np.sum(decisions != truth, axis=-1)
    bit_errors = BIT_DISTANCE[decisions ^ truth].sum(axis=-1)
    transfer = w @ actual_channel
    indices = np.arange(transfer.shape[-1])[target]
    streams = len(indices)
    diag = np.arange(streams)
    gain = transfer[..., diag, indices]
    desired = abs(gain) ** 2
    noise = noise_mw * np.sum(abs(w) ** 2, axis=-1)
    leakage = abs(transfer) ** 2
    leakage[..., diag, indices] = 0
    leakage = leakage.reshape(*desired.shape, -1, streams).sum(axis=-1)
    own = indices[0] // streams
    intra = leakage[..., own]
    others = leakage[..., np.arange(leakage.shape[-1]) != own].sum(axis=-1)
    data = truth.shape[-1]
    stats = dict(
        evm_rms=np.sqrt(np.mean(error, axis=-1)),
        symbol_errors=symbol_errors,
        bit_errors=bit_errors,
        ser=symbol_errors / data,
        ber=bit_errors / (2 * data),
        desired_gain=gain,
        desired_power=desired,
        noise_power=noise,
        interference_by_bs=leakage,
        inter_stream_power=intra,
        other_bs_power=others,
        theory_evm_rms=np.sqrt(abs(gain - 1) ** 2 + intra + others + noise),
    )
    if np.all(noise > 0) and np.all(desired > 0):
        stats["snr_db"] = 10 * np.log10(desired / noise)
        stats["sinr_db"] = 10 * np.log10(desired / (noise + intra + others))
    stats.update(_theory(transfer, noise, indices))
    return stats


def _summary(d, tx):
    by_bs = d["rx_power_mw_by_bs"].mean(axis=(0, 1, 2, 3))
    other = float(by_bs[np.arange(len(by_bs)) != tx].sum())
    variance = float(d["rx_noise_mw"].mean())
    total = d["estimate"].size
    sym = int(d["symbol_errors"].sum())
    bits = int(d["bit_errors"].sum())
    desired = d["desired_power"].sum()
    noise = d["noise_power"].sum()
    interference = d["other_bs_power"].sum() + d["inter_stream_power"].sum()
    return dict(
        input_power_mw_by_bs=by_bs.tolist(),
        input_noise_mw=variance,
        input_snr_db=_ratio_db(by_bs[tx], variance),
        input_sinr_db=_ratio_db(by_bs[tx], variance + other),
        symbols=total,
        bits=2 * total,
        symbol_errors=sym,
        bit_errors=bits,
        evm_rms=float(np.sqrt(np.mean(d["evm_rms"] ** 2))),
        ser=sym / total,
        ber=bits / (2 * total),
        theory_evm_rms=float(np.sqrt(np.mean(d["theory_evm_rms"] ** 2))),
        theory_ser=float(d["theory_ser"].mean()) if "theory_ser" in d else None,
        theory_ber=float(d["theory_ber"].mean()) if "theory_ber" in d else None,
        snr_db=_ratio_db(desired, noise),
        sinr_db=_ratio_db(desired, noise + interference) if noise > 0 else None,
        desired_power=float(d["desired_power"].mean()),
        noise_power=float(d["noise_power"].mean()),
        inter_stream_power=float(d["inter_stream_power"].mean()),
        other_bs_power=float(d["other_bs_power"].mean()),
        csi_nmse=float(d["channel_error_energy"].sum() / d["channel_energy"].sum()),
        max_condition=float(d["condition"].max()),
    )


def _effective(d, rx):
    # [carrier, frame, offset, rx_port, tx, tx_port] -> concatenated transmit streams.
    h = d["cfr"][:, :, rx].transpose(0, 1, 5, 2, 3, 4)
    ports = h.shape[-1]
    scale = np.sqrt(10 ** (d["power_dbm"] / 10) / (h.shape[2] * ports))
    return (h * scale[:, None]).reshape(*h.shape[:-2], -1)


def _process(config, d, request):
    transmitters = [n.name for n in config.link.transmitters]
    receivers = [n.name for n in config.link.receivers]
    if request.tx not in transmitters or request.rx not in receivers:
        raise ValueError("unknown joint transmitter or receiver")
    tx = transmitters.index(request.tx)
    rx = receivers.index(request.rx)
    a = config.link.antenna
    ports = a.rows * a.columns
    streams = ports * len(transmitters)
    target = slice(tx * ports, (tx + 1) * ports)
    noise_mw = 0.0 if config.noise_dbm is None else 10 ** (config.noise_dbm / 10)
    y = d["rx_grid_sqrt_mw"][:, :, rx].transpose(0, 1, 4, 2, 3)
    tones = int(np.prod(y.shape[:3]))
    products = tones * y.shape[-2] * streams
    if (
        tones * ports > 131072
        or y.size + products > 4_000_000
        or products * min(y.shape[-2], streams) > 128_000_000
    ):
        raise ValueError("receiver grid exceeds the processing budget")
    perfect = _effective(d, rx) if request.csi == "perfect" else None
    results = equalize(
        y,
        streams=streams,
        tx_ports=ports,
        tx_index=tx,
        pilots=config.pilots,
        noise_mw=noise_mw,
        method=request.method,
        perfect_channel=perfect,
    )
    # Inspect the true channel only for scoring, after LS weights and decisions are frozen.
    actual = _effective(d, rx) if perfect is None else perfect
    if perfect is None:
        _condition(actual, target, request.method, noise_mw)
    truth = d["qpsk_indices"][:, :, tx, :, config.pilots :, :].transpose(0, 1, 4, 2, 3)
    results.update(_score(results, truth, actual, target, noise_mw))
    # Expected powers in physical units before the receiver. These do not use labels.
    b = len(transmitters)
    results["rx_power_mw_by_bs"] = (abs(actual.reshape(*actual.shape[:-1], b, ports)) ** 2).sum(
        axis=-1
    )
    results["rx_noise_mw"] = np.full(actual.shape[:-1], noise_mw)
    results["channel_energy"] = np.sum(abs(actual) ** 2, axis=(-2, -1))
    results["channel_error_energy"] = np.sum(
        abs(results["estimated_effective_sqrt_mw"] - actual) ** 2, axis=(-2, -1)
    )
    results.update({k: d[k] for k in ("carrier_hz", "time_s", "offsets_hz")})
    results["data_symbol"] = np.arange(config.pilots, config.symbols_per_frame, dtype=np.int64)
    context = dict(
        tx_order=transmitters,
        selected_tx=tx,
        selected_rx=rx,
        rx_order=receivers,
        ports_per_bs=ports,
        rx_ports=y.shape[-2],
        noise_dbm_per_port_tone=config.noise_dbm,
        pilots=config.pilots,
        symbols_per_frame=config.symbols_per_frame,
        pilot_fraction=config.pilots / config.symbols_per_frame,
    )
    # Keep the summation order identical after NPZ round trips of strided views.
    return {key: np.ascontiguousarray(value) for key, value in results.items()}, context


def _csv_blocks(d):
    import csv
    import io

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    metrics = [
        name
        for name in (
            "symbol_errors",
            "bit_errors",
            "evm_rms",
            "ser",
            "ber",
            "desired_power",
            "noise_power",
            "inter_stream_power",
            "other_bs_power",
            "snr_db",
            "sinr_db",
            "theory_evm_rms",
            "theory_ser",
            "theory_ber",
        )
        if name in d
    ]
    writer.writerow(
        ["carrier_hz", "frame", "time_s", "offset_hz", "tx_port", "data_symbols", *metrics]
    )
    for n, idx in enumerate(np.ndindex(d["ser"].shape)):
        c, f, q, p = idx
        writer.writerow(
            [
                d["carrier_hz"][c],
                f,
                d["time_s"][f],
                d["offsets_hz"][q],
                p,
                len(d["data_symbol"]),
                *(d[name][idx] for name in metrics),
            ]
        )
        if n % 256 == 255:
            yield out.getvalue().encode()
            out.seek(0)
            out.truncate()
    if out.tell():
        yield out.getvalue().encode()


def _manifest(out, pin, request, d, context):
    from .bundle import hash_file

    return dict(
        schema_id="deeptelecom-receiver-result-v1",
        source="joint_simulation",
        physical_validation="unvalidated",
        joint_sha256=pin,
        request=request.model_dump(),
        data_sha256=hash_file(out / "receiver.npz"),
        table_sha256=hash_file(out / "metrics.csv"),
        axes=dict(
            estimate="carrier,frame,offset,tx_port,data_symbol",
            metrics="carrier,frame,offset,tx_port",
            interference_by_bs="carrier,frame,offset,tx_port,bs",
            rx_power_mw_by_bs="carrier,frame,offset,rx_port,bs",
            rx_noise_mw="carrier,frame,offset,rx_port",
            combiner="carrier,frame,offset,tx_port,rx_port",
            estimated_effective_sqrt_mw="carrier,frame,offset,rx_port,bs_then_port",
        ),
        assumptions=dict(
            constellation="unit QPSK, phase pi/4 + index*pi/2, natural binary 00 01 10 11",
            channel="constant across all symbols of each frame and tone",
            power="total BS mW divided equally among ports and tones",
            csi="known effective channel" if request.csi == "perfect" else "orthogonal pilot LS",
            noise="known variance, independent circular complex Gaussian samples",
            outputs="raw linear estimates of unit symbols with no post-hoc gain correction",
            theory="exact conditional independent QPSK enumeration"
            if "theory_ser" in d
            else "SER and BER omitted beyond enumeration budget",
        ),
        context=context,
        estimate_shape=list(d["estimate"].shape),
        summary=_summary(d, context["selected_tx"]),
        by_carrier=[
            dict(
                carrier_hz=float(hz),
                **_summary(
                    {key: value[i : i + 1] for key, value in d.items() if value.ndim >= 3},
                    context["selected_tx"],
                ),
            )
            for i, hz in enumerate(d["carrier_hz"])
        ],
    )


def _run(source, request, expected_sha256):
    from pathlib import Path

    from .bundle import hash_file
    from .joint import load_joint, load_joint_data

    source = Path(source)
    pin = hash_file(source / "joint.json")
    if expected_sha256 is not None and pin != expected_sha256:
        raise ValueError("joint source digest mismatch")
    data = load_joint_data(source, expected_sha256=pin)
    cfg = load_joint(source / "request.json")
    if hash_file(source / "joint.json") != pin:
        raise ValueError("joint source changed")
    d, context = _process(cfg, data, request)
    return d, context, pin


def evaluate_receiver(source, request: ReceiverConfig, out, *, expected_sha256=None):
    """Write predictions, per-tone metrics and a receipt bound to a verified joint run."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .joint_artifacts import arrays, emit_json

    request = ReceiverConfig.model_validate(request.model_dump())
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if out.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("receiver output must be outside its joint input")
    d, context, pin = _run(source, request, expected_sha256)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".receiver-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        arrays(stage / "receiver.npz", d)
        with (stage / "metrics.csv").open("xb") as f:
            f.writelines(_csv_blocks(d))
        report = _manifest(stage, pin, request, d, context)
        emit_json(stage / "receiver.json", report)
        stage.rename(out)
    return report


def _verified(source, out, expected_sha256):
    from pathlib import Path

    from .bundle import hash_file, read
    from .joint_artifacts import compare_arrays, safe_dir
    from .scenes import canonical

    out = Path(out)
    safe_dir(out, {"receiver.json", "receiver.npz", "metrics.csv"}, complete=True)
    path = out / "receiver.json"
    if expected_sha256 is not None and hash_file(path) != expected_sha256:
        raise ValueError("receiver receipt digest mismatch")
    provided = read(path)
    request = ReceiverConfig.model_validate(provided["request"])
    d, context, pin = _run(source, request, provided["joint_sha256"])
    restored = compare_arrays(out / "receiver.npz", d)
    with (out / "metrics.csv").open("rb") as stream:
        for block in _csv_blocks(restored):
            if stream.read(len(block)) != block:
                raise ValueError("receiver metrics differ from recomputed values")
        if stream.read(1):
            raise ValueError("receiver metrics contain extra rows")
    report = _manifest(out, pin, request, restored, context)
    if path.read_bytes() != canonical(report) + b"\n":
        raise ValueError("receiver report mismatch")
    return report, restored


def verify_receiver(source, out, *, expected_sha256=None):
    return _verified(source, out, expected_sha256)[0]


def load_receiver_data(source, out, *, expected_sha256=None):
    return _verified(source, out, expected_sha256)[1]
