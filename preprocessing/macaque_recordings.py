"""Readers for the macaque broadband recordings and their electrode metadata.

Brochier et al. 2018 (monkeys N and L; sessions i140703-001 and l101210-001): Blackrock .ns5/.ns6 files at 30 kHz,
0.25 uV per bit; the session .odml gives each electrode's ID (acquisition channel), connector bank, pin and
connector-aligned ID, from which the grid column and row follow (counted left to right, bottom to top; 0.4-mm pitch).
Digital events of the .nev file give the grasp trials: trial start, the two cues before switch release (grip: side
grip SG or precision grip PG; load force: low LF or high HF), switch release (SR, movement onset) and reward. Correct
trials have both cues, SR and a reward within 3 s after SR.
O'Doherty et al. (monkey Indy): NWB files at 24414.0625 Hz with electrode positions only (requires h5py).
"""
import os
import re
import struct

import numpy as np
import pandas as pd

BROCHIER_FS = 30000
BROCHIER_UV_PER_BIT = 0.25
INDY_FS = 24414.0625
PITCH_MM = 0.4

# digital event codes (as in the dataset's reach-to-grasp reader)
TRIAL_START = 65296
SG, PG, LF, HF = {65354, 65370}, {65349, 65365}, {65353, 65369}, {65350, 65366}
SR = set(range(65381, 65392)) - {65384, 65388, 65391}
REWARD = {65440, 65504, 65509, 65510, 65513, 65514}


def odml_electrodes(odml_path):
    """Electrode table (ID, bank, pin, connector-aligned ID, impedance, grid col and row) from a session .odml."""
    txt = open(odml_path, encoding="utf-8", errors="ignore").read()
    pat = re.compile(r"<value>([^<]*)<.*?</value>\s*<name>(\w+)</name>|<name>(Electrode_\d+)</name>", re.S)
    props, el = {}, []
    for m in pat.finditer(txt):
        if m.group(3):
            el.append(dict(ID=int(props["ID"]), bank=int(props["BankID"]), pin=int(props["PinID"]),
                           caid=int(props["ConnectorAlignedID"]), impedance=float(props["Impedance"])))
            props = {}
        else:
            props[m.group(2)] = m.group(1).strip()
    E = pd.DataFrame(el)
    E["col"] = (E.caid - 1) % 10; E["row"] = (E.caid - 1) // 10
    return E


def _blackrock_header(path):
    with open(path, "rb") as f:
        h = f.read(314)
        if h[:8] == b"NEURALCD":
            hb = struct.unpack("<I", h[10:14])[0]; nch = struct.unpack("<I", h[310:314])[0]
            ext = f.read(66 * nch)
            ids = np.array([struct.unpack("<H", ext[i * 66 + 2:i * 66 + 4])[0] for i in range(nch)])
            f.seek(hb); p = f.read(9); ts0, n = struct.unpack("<II", p[1:9]); off = hb + 9
        else:  # NEURALSG (file spec 2.1)
            nch = struct.unpack("<I", h[28:32])[0]; f.seek(32); ids = np.frombuffer(f.read(4 * nch), "<u4").astype(int)
            off = 32 + 4 * nch; n = (os.path.getsize(path) - off) // (2 * nch); ts0 = 0
    return ids, off, int(n), int(ts0)


def brochier_raw_path(data_dir, session):
    fn = [f for f in os.listdir(data_dir) if f.startswith(session) and f[-4:] in (".ns5", ".ns6")][0]
    return os.path.join(data_dir, fn)


def open_brochier(data_dir, session):
    """Memory-mapped raw data (samples x channels, int16) with electrode metadata in acquisition-channel order.
    xy: grid position in mm; E: the full electrode table."""
    path = brochier_raw_path(data_dir, session)
    ids, off, n, ts0 = _blackrock_header(path)
    X = np.memmap(path, "<i2", "r", offset=off, shape=(n, len(ids)))
    E = odml_electrodes(os.path.join(data_dir, session + ".odml")).set_index("ID").loc[ids].reset_index()
    xy = E[["col", "row"]].values.astype(float) * PITCH_MM
    return dict(X=X, conv=BROCHIER_UV_PER_BIT, fs=BROCHIER_FS, xy=xy, bank=E.bank.values, pin=E.pin.values,
                ts0=ts0, n=n, ids=ids, E=E)


def open_odoherty(data_dir, session):
    """Broadband data of an NWB file (uV after conversion) with electrode positions in mm; no wiring map."""
    import h5py
    f = h5py.File(os.path.join(data_dir, session + ".nwb"), "r")
    bb = f["acquisition/timeseries/broadband"]; d = bb["data"]
    em = f["general/extracellular_ephys/electrode_map"][()]
    return dict(X=d, conv=float(d.attrs["conversion"]) * 1e6, fs=INDY_FS, xy=em[:, :2] * 1000.0, bank=None, pin=None,
                ts0=0, n=int(d.shape[0]))


def nev_digital_events(nev_path):
    """Timestamps (samples) and codes of the digital-input events of a Blackrock .nev file."""
    h = open(nev_path, "rb").read(336)
    hb, pb = struct.unpack("<I", h[12:16])[0], struct.unpack("<I", h[16:20])[0]
    raw = np.fromfile(nev_path, np.uint8, offset=hb); n = len(raw) // pb; raw = raw[:n * pb].reshape(n, pb)
    ts = raw[:, 0:4].copy().view("<u4").ravel(); pid = raw[:, 4:6].copy().view("<u2").ravel()
    d = pid == 0
    return ts[d].astype(np.int64), raw[d, 8:10].copy().view("<u2").ravel().astype(int)


def grasp_trials(ts, code):
    """Correct grasp trials: switch-release time (samples), grip type and load force."""
    starts = np.flatnonzero(code == TRIAL_START)
    out = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(code)
        cs, tt = code[s:e], ts[s:e]
        srk = [i for i, c in enumerate(cs) if c in SR]
        if not srk:
            continue
        i_sr = srk[0]
        cues = cs[:i_sr]
        grip = "SG" if any(c in SG for c in cues) else ("PG" if any(c in PG for c in cues) else None)
        force = "LF" if any(c in LF for c in cues) else ("HF" if any(c in HF for c in cues) else None)
        rw = [i for i, c in enumerate(cs) if c in REWARD and tt[i] - tt[i_sr] <= 3 * 30000 and i > i_sr]
        if grip and force and rw:
            out.append(dict(t_sr=int(tt[i_sr]), grip=grip, force=force))
    return pd.DataFrame(out)


def adjacent_pins(bank, pin, iu):
    """Pairs on the same connector bank with pin numbers differing by one."""
    return (bank[iu[0]] == bank[iu[1]]) & (np.abs(pin[iu[0]] - pin[iu[1]]) == 1)
