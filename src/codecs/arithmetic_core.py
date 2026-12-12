"""32-bit heltalls aritmetisk koder (E1/E2/E3 skalering)."""


class IntArithmeticEncoder:
    __slots__ = ("low", "high", "pending", "bit_count")
    TOP = 0xFFFFFFFF
    HALF = 0x80000000
    Q1 = 0x40000000
    Q3 = 0xC0000000

    def __init__(self) -> None:
        self.low = 0
        self.high = self.TOP
        self.pending = 0
        self.bit_count = 0

    def encode_symbol(self, cum_low: int, cum_high: int, total: int) -> None:
        rng = self.high - self.low + 1
        self.high = self.low + (rng * cum_high) // total - 1
        self.low = self.low + (rng * cum_low) // total
        while True:
            if self.high < self.HALF:
                self.bit_count += 1 + self.pending
                self.pending = 0
                self.low <<= 1
                self.high = (self.high << 1) | 1
            elif self.low >= self.HALF:
                self.bit_count += 1 + self.pending
                self.pending = 0
                self.low = (self.low - self.HALF) << 1
                self.high = ((self.high - self.HALF) << 1) | 1
            elif self.low >= self.Q1 and self.high < self.Q3:
                self.pending += 1
                self.low = (self.low - self.Q1) << 1
                self.high = ((self.high - self.Q1) << 1) | 1
            else:
                break

    def finish_bytes(self) -> int:
        self.pending += 1
        self.bit_count += 1 + self.pending + 2
        return (self.bit_count + 7) // 8
