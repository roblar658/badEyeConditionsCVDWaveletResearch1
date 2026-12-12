"""Standard JPEG Annex K Huffman-baseline for referansesammenligning."""

from typing import List, Tuple

JPEG_STD_DC_LEN = [2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9]


def _jpeg_ac_huff_len(tok: int) -> int:
    if tok == 12:
        return 4
    if tok == 13:
        return 11
    rel = tok - 14
    run = rel // 10
    sz = (rel % 10) + 1
    if run == 0:
        return [2, 2, 3, 4, 5, 7, 8, 10, 16, 16][min(sz - 1, 9)]
    if run == 1:
        return [4, 5, 7, 9, 11, 16, 16, 16, 16, 16][min(sz - 1, 9)]
    if run <= 4:
        return min(16, 4 + run + sz * 2)
    return min(16, 7 + run // 2 + sz * 2)


def encode_standard_jpeg_huffman(ch_tokens: List[Tuple[List[int], List[int], int]]) -> int:
    total_bits = 0
    for tokens, _zones, extra_bits in ch_tokens:
        for t in tokens:
            total_bits += JPEG_STD_DC_LEN[t] if t < 12 else _jpeg_ac_huff_len(t)
        total_bits += extra_bits
    return (total_bits + 7) // 8 + 420
