"""Static time-domain reference, versioned separately from the joint QPSK grid."""

from __future__ import annotations

import numpy as np
from scipy.signal import convolve

from .signal_inputs import inputs


def _kernel(delays, gains, limit, pad):
    """Continuous signed taps sampled with a common integer implementation delay."""
    result = np.zeros(limit + 1, dtype=complex)
    for delay, gain in zip(delays, gains, strict=True):
        j = int(np.floor(delay))
        if not pad:
            f = delay - j
            result[j] += gain * (1 - f)
            if f:
                result[j + 1] += gain * f
        else:
            x = np.arange(-pad, pad + 1)
            window = np.sinc(x - (delay - j)) * np.kaiser(len(x), 8.6)
            result[j : j + len(x)] += gain * window / window.sum()
    return result


def links(c, raw):
    """Build FIRs from the verified weather-adjusted CIR exactly once."""
    from .signal_channel import cir_to_cfr

    fs = c.channel.radio.sample_rate_hz
    pad = c.half_width if c.kernel == "sinc" else 0
    delay = raw["tau_s"].astype(float) * fs
    active = raw["valid"] & (np.abs(raw["cir"][:, 0, :, 0]) > 0)
    maximum = delay[active].max(initial=0)
    size = int(np.floor(maximum)) + 2 * pad if pad else int(np.ceil(maximum))
    if size > c.delay_limit:
        raise ValueError(f"solved {size}-sample delay exceeds the declared delay limit")
    if c.guard_samples is not None and c.guard_samples < size:
        raise ValueError("guard cannot contain the full impulse response")
    from .signal_channel.separation import pilot_shape

    pilot_shape(len(c.channel.transmitters), c.pilot_length, size)
    frequencies = np.fft.fftshift(np.fft.fftfreq(512, 1 / fs))
    nr, nt = delay.shape[:2]
    taps = np.zeros((nr, nt, size + 1), complex)
    ideal = np.zeros((nr, nt, len(frequencies)), complex)
    paths = {}
    toa_s = np.zeros((nr, nt), dtype=float)
    toa_valid = np.zeros((nr, nt), dtype=bool)
    for j, rx in enumerate(c.channel.receivers):
        for i, tx in enumerate(c.channel.transmitters):
            valid = active[j, i]
            g = raw["cir"][j, 0, i, 0, valid].astype(complex)
            tau = raw["tau_s"][j, i, valid].astype(float)
            if len(tau):
                toa_s[j, i] = float(np.min(tau))
                toa_valid[j, i] = True
            taps[j, i] = _kernel(tau * fs, g, size, pad)
            if len(g):
                ideal[j, i] = cir_to_cfr(g, tau, frequencies)
            paths[(rx.name, tx.name)] = dict(
                path_gains=g,
                path_delays_s=tau,
                pathloss_db=-20 * np.log10(abs(g)),
                weather_loss_db=raw["weather_loss_db"][j, i, valid],
                path_gains_raw=raw["a_raw"][j, 0, i, 0, valid],
                cfr=ideal[j, i],
                frequencies_hz=frequencies,
                sample_rate_hz=np.array(fs),
                tx_id=np.asarray(tx.name),
                rx_id=np.asarray(rx.name),
            )
    discrete = np.fft.fftshift(np.fft.fft(taps, n=512, axis=-1), axes=-1) * np.exp(
        2j * np.pi * frequencies * pad / fs
    )
    return dict(
        toa_s=toa_s,
        tdoa_s=toa_s - toa_s[:, :1],
        toa_valid=toa_valid,
        taps=taps,
        tap_delay_s=(np.arange(size + 1) - pad) / fs,
        frequency_offset_hz=frequencies,
        ideal_cfr=ideal,
        fir_cfr=discrete,
        num_paths=raw["valid"].sum(-1, dtype=np.int64),
    ), paths


def _observe(waveform, taps, noise_std, seed):
    nr, nt, width = taps.shape
    n = waveform.shape[-1] + width - 1
    parts = np.empty((nr, nt, n), complex)
    for r, t in np.ndindex(nr, nt):
        parts[r, t] = convolve(waveform[t].astype(complex), taps[r, t], mode="full")
    rng = np.random.default_rng(seed)
    noise = (noise_std / np.sqrt(2)) * (
        rng.standard_normal((nr, n)) + 1j * rng.standard_normal((nr, n))
    )
    return parts, noise, parts.sum(axis=1) + noise


def observe(c, channel_data):
    from .signal_channel import build_training_frames, orthogonal_pilots, separate_and_recover

    d, paths = links(c, channel_data)
    q = c.channel
    rate = q.radio.sample_rate_hz
    txs = [tx.name for tx in q.transmitters]
    rxs = [rx.name for rx in q.receivers]
    raw, payload, info = inputs(c)
    delay = d["taps"].shape[-1] - 1
    guard = max(delay + 4, 8) if c.guard_samples is None else c.guard_samples
    power = np.array(
        [tx.power_dbm if tx.power_dbm is not None else q.radio.power_dbm for tx in q.transmitters],
        float,
    )
    scale = 10 ** (power[:, None] / 20)
    codes = orthogonal_pilots(len(txs), c.pilot_length, seed=c.pilot_seed)
    code = {name: arr for name, arr in zip(txs, codes.values(), strict=True)}
    frames, layout = build_training_frames(
        dict(zip(txs, payload, strict=True)), code, guard_samples=guard
    )
    # Boundaries and timing are known. Supply only the received stream, codebook and
    # fixed layout to the estimator. Reference IQ is used only when computing EVM.
    tx_iq = payload * scale
    tx_coded = np.stack([frames[tx] for tx in txs]) * scale
    raw_parts, raw_noise, uncoded = _observe(
        tx_iq, d["taps"], c.noise_std, np.random.SeedSequence([c.noise_seed, 1])
    )
    parts, noise, received = _observe(tx_coded, d["taps"], c.noise_std, c.noise_seed)
    recovered = np.zeros((len(rxs), *payload.shape), np.complex64)
    estimated = np.zeros_like(d["taps"], np.complex64)
    residual = np.zeros((len(rxs), c.payload_samples), np.float32)
    ready = np.zeros(len(rxs), dtype=bool)
    diagnostics = {}
    for j, name in enumerate(rxs):
        if not np.all(np.any(d["taps"][j] != 0, axis=-1)):
            diagnostics[name] = dict(status="unavailable", reason="no_link", sources={})
            continue
        result = separate_and_recover(
            received[j], pilots=code, layout=layout, max_delay_samples=delay
        )
        for i, tx in enumerate(txs):
            recovered[j, i] = result["recovered_payloads"][tx]
            estimated[j, i] = result["estimated_taps"][tx]
        ready[j] = True
        residual[j] = result["block_fit_relative_residuals"]
        diagnostics[name] = dict(
            status="ok",
            pilot_rank=int(result["pilot_rank"]),
            pilot_condition=float(result["pilot_condition"]),
            payload_rank=int(result["payload_rank"]),
            payload_condition=float(result["payload_condition"]),
            pilot_fit_relative_residual=float(result["pilot_fit_relative_residual"]),
            mean_block_fit_relative_residual=float(result["mean_block_fit_relative_residual"]),
        )
    shift = c.half_width if c.kernel == "sinc" else 0
    d.update(
        source_prefix=raw,
        payload=payload,
        tx_power_dbm=power,
        pilot=np.stack(list(code.values())),
        tx_sqrt_mw=tx_iq,
        contribution_sqrt_mw=raw_parts,
        noise_sqrt_mw=raw_noise,
        rx_sqrt_mw=uncoded,
        coded_tx_sqrt_mw=tx_coded,
        coded_contribution_sqrt_mw=parts,
        coded_noise_sqrt_mw=noise,
        coded_rx_sqrt_mw=received,
        estimated_taps_sqrt_mw=estimated,
        recovered=recovered,
        recovery_available=ready,
        block_fit_residual=residual,
        time_s=(np.arange(uncoded.shape[-1]) - shift) / rate,
        coded_time_s=(np.arange(received.shape[-1]) - shift) / rate,
        sample_rate_hz=np.array(rate),
        frequency_hz=np.array(q.radio.frequency_hz),
        tx_m=np.asarray([tx.position_m for tx in q.transmitters]),
        rx_m=np.asarray([rx.position_m for rx in q.receivers]),
    )
    return d, paths, info, diagnostics, layout


def metrics(c, d, diagnostics):
    """References are visible to this scoring stage only."""
    rows = {}

    def ratio(x, y):
        return float(np.linalg.norm(x - y) / np.linalg.norm(y))

    subband = abs(d["frequency_offset_hz"]) <= c.channel.radio.bandwidth_hz / 2
    for j, rx in enumerate(c.channel.receivers):
        row = dict(diagnostics[rx.name])
        if row["status"] == "ok":
            row["sources"] = {}
            for i, tx in enumerate(c.channel.transmitters):
                evm = ratio(d["recovered"][j, i].astype(complex), d["payload"][i].astype(complex))
                truth = d["taps"][j, i] * 10 ** (d["tx_power_dbm"][i] / 20)
                ideal = d["ideal_cfr"][j, i, subband]
                row["sources"][tx.name] = dict(
                    nmse=evm**2,
                    evm_rms=evm,
                    tap_relative_l2=ratio(d["estimated_taps_sqrt_mw"][j, i], truth),
                    fir_inband_relative_l2=ratio(d["fir_cfr"][j, i, subband], ideal)
                    if np.any(ideal)
                    else None,
                )
        rows[rx.name] = row
    return rows


def diagnostics(c, d):
    """Report active-chip and frame mean power and rectangular-window spectral leakage.

    FFT bins refer to the captured finite complex sequence. They are not an RF mask
    certification. The error passband never filters or changes the transmitted IQ.
    """
    from scipy.fft import fft, fftfreq, next_fast_len

    fs = c.channel.radio.sample_rate_hz
    half = c.channel.radio.bandwidth_hz / 2
    delay = d["taps"].shape[-1] - 1
    guard = max(8, delay + 4) if c.guard_samples is None else c.guard_samples

    def describe(x):
        x = np.asarray(x, dtype=complex)
        n = next_fast_len(x.size)
        spectrum = abs(fft(x, n)) ** 2
        mask = abs(fftfreq(n, 1 / fs)) <= half
        return dict(
            samples=int(x.size),
            nfft=int(n),
            inband_bins=int(mask.sum()),
            mean_dbm=float(10 * np.log10(np.mean(abs(x) ** 2))),
            out_of_band_energy_fraction=float(spectrum[~mask].sum() / spectrum.sum()),
        )

    stations = {}
    for i, tx in enumerate(c.channel.transmitters):
        stations[tx.name] = dict(
            active_dbm=float(d["tx_power_dbm"][i]),
            raw=describe(d["tx_sqrt_mw"][i]),
            coded=describe(d["coded_tx_sqrt_mw"][i]),
        )
    bins = int(np.count_nonzero(abs(d["frequency_offset_hz"]) <= half))
    active = (abs(d["taps"]) > 0).any(axis=-1)
    return dict(
        schema_id="deeptelecom-signal-diagnostics-v1",
        physical_validation="unvalidated",
        sample_rate_hz=fs,
        passband_hz=2 * half,
        bandwidth_role="CFR diagnostic range, no pulse shaping",
        pilot_length=c.pilot_length,
        guard_samples=guard,
        active_fraction=c.pilot_length / (c.pilot_length + guard),
        effective_payload_rate_hz=fs * c.payload_samples / d["coded_tx_sqrt_mw"].shape[1],
        fir_bins=bins,
        dc_only=bins == 1,
        valid_geometric_paths=int(d["num_paths"].sum()),
        nonzero_links=int(active.sum()),
        stations=stations,
    )


def axes():
    a = {}

    def add(names, dims):
        for key in names.split():
            a[key] = dims.split()

    add("frequency_hz sample_rate_hz", "")
    add("tx_m", "tx xyz")
    add("rx_m", "rx xyz")
    add("tx_power_dbm", "tx")
    add("num_paths", "rx tx")
    add("taps estimated_taps_sqrt_mw", "rx tx tap")
    add("tap_delay_s", "tap")
    add("toa_s tdoa_s", "rx tx")
    add("toa_valid", "rx tx")
    add("frequency_offset_hz", "frequency")
    add("ideal_cfr fir_cfr", "rx tx frequency")
    add("time_s", "received_sample")
    add("coded_time_s", "received_chip")
    add("source_prefix payload tx_sqrt_mw", "tx sample")
    add("pilot", "tx code")
    add("noise_sqrt_mw rx_sqrt_mw", "rx received_sample")
    add("contribution_sqrt_mw", "rx tx received_sample")
    add("coded_tx_sqrt_mw", "tx chip")
    add("coded_noise_sqrt_mw coded_rx_sqrt_mw", "rx received_chip")
    add("coded_contribution_sqrt_mw", "rx tx received_chip")
    add("recovered", "rx tx sample")
    add("recovery_available", "rx")
    add("block_fit_residual", "rx sample")
    return a
