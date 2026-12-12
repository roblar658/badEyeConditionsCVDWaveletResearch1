"""Tokenisering for både 8x8 DCT-blokker og multi-level Wavelet-subbånd."""

from typing import List, Tuple
import numpy as np


def amplitude_category(val: int) -> int:
    v = abs(int(val))
    return 0 if v == 0 else v.bit_length()


def tokenize_dct_channel(zz: np.ndarray) -> Tuple[List[int], List[int], int]:
    """
    Konverterer zig-zag-blokker til (tokens, zones, extra_bits):
      - DC DPCM kategori: token 0..11 (sone 0)
      - AC EOB: token 12 (sone 4)
      - AC ZRL (16 nuller): token 13
      - AC (run, size): token 14 + run*10 + (size-1)
      - sone: 0=DC, 1=Low-AC, 2=Mid-AC, 3=High-AC, 4=EOB
    """
    tokens: List[int] = []
    zones: List[int] = []
    extra_bits = 0
    prev_dc = 0
    for row in zz:
        dc_diff = int(row[0]) - prev_dc
        prev_dc = int(row[0])
        dc_cat = min(amplitude_category(dc_diff), 11)
        tokens.append(dc_cat)
        zones.append(0)
        extra_bits += dc_cat

        nz = np.nonzero(row[1:])[0]
        if len(nz) == 0:
            tokens.append(12)
            zones.append(4)
            continue
        last_nz = int(nz[-1]) + 1
        zero_run = 0
        for idx in range(1, last_nz + 1):
            val = int(row[idx])
            if val == 0:
                zero_run += 1
                if zero_run == 16:
                    tokens.append(13)
                    zones.append(1 if idx <= 10 else (2 if idx <= 30 else 3))
                    zero_run = 0
            else:
                sz = min(amplitude_category(val), 10)
                tok = 14 + zero_run * 10 + (sz - 1)
                tokens.append(tok)
                zones.append(1 if idx <= 10 else (2 if idx <= 30 else 3))
                extra_bits += sz
                zero_run = 0
        if last_nz < 63:
            tokens.append(12)
            zones.append(4)
    return tokens, zones, extra_bits


def _tokenize_subband_2d(sb: np.ndarray, zone_id: int, col_major: bool = False) -> Tuple[List[int], List[int], int]:
    """
    Skanner et 2D detalj-subbånd i retningsjustert blokk-rekkefølge (8x8 fliser)
    slik at lokale kanter og tomme områder pakkes med EOB / run-length.
    """
    arr = sb.T if col_major else sb
    h, w = arr.shape
    tokens: List[int] = []
    zones: List[int] = []
    extra_bits = 0

    tile = 8
    for r0 in range(0, h, tile):
        r1 = min(r0 + tile, h)
        for c0 in range(0, w, tile):
            c1 = min(c0 + tile, w)
            flat = arr[r0:r1, c0:c1].ravel()
            nz = np.nonzero(flat)[0]
            if len(nz) == 0:
                tokens.append(12)  # EOB for tom 8x8 wavelet-flis
                zones.append(4)
                continue
            last_nz = int(nz[-1])
            zero_run = 0
            for idx in range(last_nz + 1):
                val = int(flat[idx])
                if val == 0:
                    zero_run += 1
                    if zero_run == 16:
                        tokens.append(13)  # ZRL
                        zones.append(zone_id)
                        zero_run = 0
                else:
                    sz = min(amplitude_category(val), 10)
                    tok = 14 + zero_run * 10 + (sz - 1)
                    tokens.append(tok)
                    zones.append(zone_id)
                    extra_bits += sz
                    zero_run = 0
            if last_nz < len(flat) - 1:
                tokens.append(12)
                zones.append(4)
    return tokens, zones, extra_bits


def tokenize_wavelet_channel(
    q_ll: np.ndarray,
    q_details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[List[int], List[int], int]:
    """
    Tokeniserer et kvantisert multi-level wavelet-bilde med identisk symbolalfabet
    som DCT CVD-MAC for 100% rettferdig sammenligning:
      - LL subbånd: 2D MED-prediksjon (JPEG-LS stil) -> residual kategori 0..11 (sone 0)
      - Groveste detaljnivå (LH/HL): sone 1
      - Mellomnivå / grov HH: sone 2
      - Fineste detaljnivå (LH1/HL1/HH1): sone 3
      - Tom flis / EOB: token 12 (sone 4)
    """
    tokens: List[int] = []
    zones: List[int] = []
    extra_bits = 0

    # 1. LL-subbånd med 2D Median Edge Detector (MED) DPCM
    lh_ll, lw_ll = q_ll.shape
    for r in range(lh_ll):
        for c in range(lw_ll):
            if r == 0 and c == 0:
                pred = 0
            elif r == 0:
                pred = int(q_ll[r, c - 1])
            elif c == 0:
                pred = int(q_ll[r - 1, c])
            else:
                a = int(q_ll[r, c - 1])
                b = int(q_ll[r - 1, c])
                d = int(q_ll[r - 1, c - 1])
                if d >= max(a, b):
                    pred = min(a, b)
                elif d <= min(a, b):
                    pred = max(a, b)
                else:
                    pred = a + b - d
            diff = int(q_ll[r, c]) - pred
            cat = min(amplitude_category(diff), 11)
            tokens.append(cat)
            zones.append(0)
            extra_bits += cat

    # 2. Detalj-subbånd fra groveste til fineste nivå
    levels = len(q_details)
    for lv in range(levels - 1, -1, -1):
        q_lh, q_hl, q_hh = q_details[lv]
        # Kartlegg nivå til sone 1 (grovest), 2 (mellom), 3 (finest)
        if lv == 0:
            z_hv, z_hh = 3, 3
        elif lv == levels - 1:
            z_hv, z_hh = 1, 2
        else:
            z_hv, z_hh = 2, 3

        for sb, zid, cmaj in ((q_lh, z_hv, True), (q_hl, z_hv, False), (q_hh, z_hh, False)):
            t_sb, z_sb, eb_sb = _tokenize_subband_2d(sb, zone_id=zid, col_major=cmaj)
            tokens.extend(t_sb)
            zones.extend(z_sb)
            extra_bits += eb_sb

    return tokens, zones, extra_bits
