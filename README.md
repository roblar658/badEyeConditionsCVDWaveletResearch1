# CVD-Tilpasset Wavelet vs. DCT Pipeline (med CVD-MAC)

> **Forskningsartikkel:** [*Multiresolution Wavelet Transforms and CVD-MAC Entropy Coding for Color Vision Deficiency*](paper/CVD_Wavelet_vs_DCT_Paper.pdf)

## Arkitektur
<img width="2000" height="2588" alt="image" src="https://github.com/user-attachments/assets/e3e5abe3-407c-4e97-bd19-d1d911fe4149" />

## Resultatbilder

### Naturlig fotografi (Scarlet Macaw)
![BD-Rate matrise](resultater/ai_papegoye/visualisering_bdrate_matrise.png)
![RD-kurver CVD](resultater/ai_papegoye/visualisering_rd_kurver_cvd.png)

### Kalibreringsmål (ColorChecker + Ishihara)
![BD-Rate matrise kalibrering](resultater/kalibrering/visualisering_bdrate_matrise.png)
![Wavelets vs DCT Q75](resultater/kalibrering/visualisering_wavelets_vs_dct_Q75.png)

Videreutvikling av den vinnende **CVD-MAC**-løsningen der 8×8 DCT erstattes og sammenlignes direkte mot **7 ulike multi-level 2D wavelets** (implementert fra bunnen uten eksterne wavelet-biblioteker) på tvers av alle 5 synsprofiler:
- **Normalt syn**
- **Protanopi** (rød-blind / mangler L-kjegler)
- **Deuteranopi** (grønn-blind / mangler M-kjegler)
- **Tritanopi** (blå–gul-blind / mangler S-kjegler)
- **Akromatopsi** (total fargeblindhet — eksakt lineær-lys luminans i 4:0:0)

## Hovedfunn (BD-Rate ved lik CVD-perseptuell PSNR, $Q \in \{35, 55, 75, 90\}$, $L = 3$)

- **Naturlige fotografier (Scarlet Macaw, $384 \times 288$):** **CDF 9/7 + CVD-MAC** er best på alle fem synsprofiler med **−36,1 %** gjennomsnittlig CVD BD-Rate mot standard JPEG (**−17,0 %** ekstra besparelse utover forrige beste `CVD-DCT + CVD-MAC`). Nær-symmetrisk `Symlet sym4` (**−33,0 %**) slår `Daubechies db4` (**−31,7 %**) ved lik filterlengde (8 taps), mens 2-taps `Haar` taper mot `CVD-DCT` (**+13,3 %**).
- **Skarp syntetisk grafikk (ColorChecker + Ishihara, $256 \times 256$):** Kort-støtte-wavelets dominerer fordi de unngår ringing over harde fargeoverganger: **CDF 5/3** oppnår **−49,9 %** mot standard JPEG (**−22,8 %** mot `CVD-DCT`), tett fulgt av **Haar** (**−49,8 %**) og **CDF 9/7** (**−48,8 %**).
- **Akromatopsi (4:0:0 lineær-lys luminans):** Eliminering av gamma-indusert luminansfeil (opptil 3,7 dB) gir opptil **−72,2 %** BD-Rate-reduksjon på grafikk og **−45,4 %** på foto.

### Tabell I: BD-Rate (%) mot Standard Normal Huffman JPEG — Scarlet Macaw ($384 \times 288$)

| Transform + Entropikoder | Normal | Protan. | Deuter. | Tritan. | Akrom. | Snitt CVD | vs. CVD-DCT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard JPEG (DCT + Huffman) | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 0,0 % | +30,8 % |
| CVD-DCT + CVD-MAC (forrige beste) | −19,0 % | −22,3 % | −17,6 % | −20,7 % | −31,9 % | −23,1 % | 0,0 % |
| W1. Haar (db1) + CVD-MAC | −7,3 % | −11,2 % | −6,1 % | −9,7 % | −24,3 % | −12,8 % | +13,3 % |
| W2. CDF 5/3 (LeGall) + CVD-MAC | −26,2 % | −29,1 % | −24,9 % | −28,4 % | −41,2 % | −30,9 % | −10,2 % |
| **W3. CDF 9/7 (JPEG2000) + CVD-MAC** | **−31,5 %** | **−34,7 %** | **−30,4 %** | **−33,8 %** | **−45,4 %** | **−36,1 %** | **−17,0 %** |
| W4. Daubechies db2 + CVD-MAC | −20,4 % | −24,1 % | −19,5 % | −22,6 % | −35,3 % | −25,4 % | −3,0 % |
| W5. Daubechies db4 + CVD-MAC | −26,7 % | −30,5 % | −26,0 % | −28,8 % | −41,5 % | −31,7 % | −11,3 % |
| W6. Symlet sym4 + CVD-MAC | −28,5 % | −32,0 % | −27,5 % | −30,3 % | −42,1 % | −33,0 % | −12,9 % |
| W7. Coiflet coif1 + CVD-MAC | −21,2 % | −24,4 % | −19,7 % | −23,3 % | −35,9 % | −25,8 % | −3,6 % |

### Tabell II: BD-Rate (%) mot Standard Normal Huffman JPEG — ColorChecker + Ishihara ($256 \times 256$)

| Transform + Entropikoder | Normal | Protan. | Deuter. | Tritan. | Akrom. | Snitt CVD | vs. CVD-DCT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CVD-DCT + CVD-MAC (forrige beste) | −27,4 % | −28,2 % | −35,2 % | −19,6 % | −62,3 % | −36,3 % | 0,0 % |
| W1. Haar (db1) + CVD-MAC | −39,6 % | −40,6 % | −51,6 % | −36,6 % | −70,5 % | −49,8 % | −21,0 % |
| **W2. CDF 5/3 (LeGall) + CVD-MAC** | **−39,4 %** | **−45,1 %** | **−51,0 %** | **−31,2 %** | **−72,2 %** | **−49,9 %** | **−22,8 %** |
| W3. CDF 9/7 (JPEG2000) + CVD-MAC | −40,3 % | −44,1 % | −45,9 % | −34,0 % | −71,1 % | −48,8 % | −20,3 % |
| W6. Symlet sym4 + CVD-MAC | −35,7 % | −39,2 % | −40,9 % | −30,7 % | −68,3 % | −44,8 % | −13,7 % |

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
