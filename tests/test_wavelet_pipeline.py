"""Enhetstester for alle 7 wavelets, eksakt invers, CVD-fargerom, BD-Rate og pipeline."""

import unittest
import numpy as np

from src.cvd import CVD_PROFILES, rgb_to_cvd_ycbcr, cvd_ycbcr_to_rgb, simulate_cvd
from src.transforms import WAVELET_NAMES, TRANSFORM_NAMES, dwt2d_multilevel, idwt2d_multilevel
from src.pipeline import (
    generate_synthetic_test_image,
    evaluate_all_transforms,
    run_rd_and_bdrate_analysis,
)


class TestCVDWaveletPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.img = generate_synthetic_test_image(64, 64)

    def test_all_7_wavelets_exact_reconstruction(self) -> None:
        """Alle 7 wavelets (både ortogonale og lifting) skal rekonstruere vilkårlig bilde med feil < 1e-11."""
        rng = np.random.default_rng(123)
        arr = rng.uniform(0.0, 255.0, size=(77, 93))
        for wname in WAVELET_NAMES:
            ll, dets, sh = dwt2d_multilevel(arr, wname, levels=3)
            rec = idwt2d_multilevel(ll, dets, sh, wname)
            self.assertEqual(rec.shape, arr.shape)
            max_err = float(np.max(np.abs(arr - rec)))
            self.assertLess(max_err, 1e-11, f"Inversfeil for {wname}: {max_err}")

    def test_color_space_roundtrip(self) -> None:
        """CVD-fargerom skal være reversibelt (+/- 1) for dikromasi og eksakt på lineær luminans for akromatopsi."""
        for prof in CVD_PROFILES:
            Y, Cb, Cr = rgb_to_cvd_ycbcr(self.img, prof, use_adaptation=True)
            rec = cvd_ycbcr_to_rgb(Y, Cb, Cr, prof, use_adaptation=True)
            if prof == "Akromatopsi (Total)":
                sim = simulate_cvd(self.img, prof)
                max_err = int(np.max(np.abs(sim.astype(np.int16) - rec.astype(np.int16))))
                self.assertLessEqual(max_err, 1)
            else:
                max_err = int(np.max(np.abs(self.img.astype(np.int16) - rec.astype(np.int16))))
                self.assertLessEqual(max_err, 1)

    def test_all_9_transforms_evaluate(self) -> None:
        outs, res = evaluate_all_transforms(self.img, "Protanopi (Rød-blind)", quality=75, levels=3)
        self.assertEqual(len(res), len(TRANSFORM_NAMES))
        self.assertEqual(len(outs), len(TRANSFORM_NAMES))
        for r in res:
            self.assertGreater(r.compressed_bytes, 0)
            self.assertGreater(r.bpp, 0.0)
            self.assertGreater(r.cvd_psnr_db, 20.0)

    def test_rd_and_bdrate_pipeline(self) -> None:
        rd_res, bd_res = run_rd_and_bdrate_analysis(self.img, qualities=(40, 65, 85), levels=2)
        self.assertEqual(len(rd_res), 3 * len(CVD_PROFILES) * len(TRANSFORM_NAMES))
        self.assertEqual(len(bd_res), len(CVD_PROFILES) * len(TRANSFORM_NAMES))


if __name__ == "__main__":
    unittest.main()
