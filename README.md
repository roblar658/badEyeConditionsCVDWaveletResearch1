# CVD-Tilpasset Wavelet vs. DCT Pipeline (med CVD-MAC)

Videreutvikling av den vinnende **CVD-MAC**-løsningen der 8×8 DCT erstattes og sammenlignes direkte mot **7 ulike multi-level 2D wavelets** (implementert fra bunnen uten eksterne wavelet-biblioteker) på tvers av alle 5 synsprofiler:
- **Normalt syn**
- **Protanopi** (rød-blind / mangler L-kjegler)
- **Deuteranopi** (grønn-blind / mangler M-kjegler)
- **Tritanopi** (blå–gul-blind / mangler S-kjegler)
- **Akromatopsi** (total fargeblindhet — eksakt lineær-lys luminans i 4:0:0)

## Implementerte transformer (9 totalt)

1. `Standard JPEG (DCT + Huffman)` — Standard BT.601 referanse
2. `CVD-DCT + CVD-MAC` — Forrige vinnerløsning (8×8 DCT)
3. `Wavelet: Haar (db1) + CVD-MAC` — 2-taps ortogonal
4. `Wavelet: CDF 5/3 (LeGall) + CVD-MAC` — JPEG2000 reversibel biortogonal lifting
5. `Wavelet: CDF 9/7 (JPEG2000) + CVD-MAC` — JPEG2000 tapsbasert biortogonal lifting
6. `Wavelet: Daubechies db2 + CVD-MAC` — 4-taps ortogonal
7. `Wavelet: Daubechies db4 + CVD-MAC` — 8-taps ortogonal
8. `Wavelet: Symlet sym4 + CVD-MAC` — 8-taps nær-symmetrisk ortogonal
9. `Wavelet: Coiflet coif1 + CVD-MAC` — 6-taps nær-symmetrisk ortogonal

Alle 7 wavelets har algebraisk eksakt invers (`feil < 1e-11`), automatisk syntese-$L_2$-normalisering, dead-zone subbånd-kvantisering, 2D MED-prediksjon på LL-subbåndet og retningsjustert blokk-tokenisering inn i **CVD-MAC**.

## Kom i gang

```bash
pip install -r requirements.txt

# Start ryddig, DPI-tilpasset Tkinter GUI (5 faner inkl. Wavelet-pyramide og RD-kurver):
python main.py

# Kjør komplett CLI-benchmark + BD-Rate på et valgfritt bilde:
python main.py --benchmark --image assets/bilder/ai_01_papegoye_regnskog.jpg --levels 3 --out resultater/ai_papegoye

# Kjør enhetstester:
python -m unittest discover -s tests -v
```
