# -*- coding: utf-8 -*-
"""Test suite TDD untuk Hand Tracking Filter HD (6 Gestur + Person Segmentation)."""

from __future__ import annotations

import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hand_tracking_filter as htf


def make_synthetic_pose(name: str) -> list[list[htf.Point2D]]:
    """Membangun pose 21 landmark tangan realistis untuk pengujian klasifikasi gestur."""
    def fist(ox: float, oy: float) -> list[htf.Point2D]:
        pts = [htf.Point2D(ox, oy) for _ in range(21)]
        pts[0] = htf.Point2D(ox, oy)
        pts[1] = htf.Point2D(ox - 0.03, oy - 0.02)
        pts[2] = htf.Point2D(ox - 0.05, oy - 0.05)
        pts[3] = htf.Point2D(ox - 0.03, oy - 0.06)
        pts[4] = htf.Point2D(ox - 0.01, oy - 0.06)
        pts[5] = htf.Point2D(ox - 0.03, oy - 0.09)
        pts[9] = htf.Point2D(ox, oy - 0.10)
        pts[13] = htf.Point2D(ox + 0.03, oy - 0.09)
        pts[17] = htf.Point2D(ox + 0.06, oy - 0.08)
        for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            bx, by = pts[mcp].x, pts[mcp].y
            pts[pip] = htf.Point2D(bx, by - 0.015)
            pts[dip] = htf.Point2D(bx, by + 0.012)
            pts[tip] = htf.Point2D(bx, by + 0.030)
        return pts

    if name == "NEUTRAL_OPEN":
        # Telapak tangan santai menyamping / C-claw terbuka -> None
        h1 = fist(0.34, 0.68)
        for idx, (mcp, pip, dip, tip) in enumerate(((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))):
            h1[pip] = htf.Point2D(0.38, 0.54 + idx * 0.02)
            h1[dip] = htf.Point2D(0.43, 0.55 + idx * 0.02)
            h1[tip] = htf.Point2D(0.47, 0.57 + idx * 0.02)
        h1[4] = htf.Point2D(0.45, 0.66)
        return [h1]

    if name == "THUMBS_UP":
        h1 = fist(0.35, 0.64)
        h1[2] = htf.Point2D(0.36, 0.57)
        h1[3] = htf.Point2D(0.36, 0.49)
        h1[4] = htf.Point2D(0.36, 0.40)
        return [h1]

    if name == "THUMBS_DOWN":
        h1 = fist(0.35, 0.46)
        h1[1] = htf.Point2D(0.37, 0.49)
        h1[2] = htf.Point2D(0.39, 0.52)
        h1[3] = htf.Point2D(0.41, 0.58)
        h1[4] = htf.Point2D(0.43, 0.65)
        for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            h1[mcp] = htf.Point2D(0.36, 0.50)
            h1[pip] = htf.Point2D(0.33, 0.53)
            h1[dip] = htf.Point2D(0.34, 0.55)
            h1[tip] = htf.Point2D(0.36, 0.54)
        return [h1]

    if name == "LOVE":
        h1 = fist(0.38, 0.72)
        h2 = fist(0.62, 0.72)
        h1[3], h1[4] = htf.Point2D(0.45, 0.74), htf.Point2D(0.49, 0.76)
        h2[3], h2[4] = htf.Point2D(0.55, 0.74), htf.Point2D(0.51, 0.76)
        h1[5], h1[6], h1[7], h1[8] = htf.Point2D(0.41, 0.64), htf.Point2D(0.44, 0.58), htf.Point2D(0.47, 0.60), htf.Point2D(0.49, 0.63)
        h2[5], h2[6], h2[7], h2[8] = htf.Point2D(0.59, 0.64), htf.Point2D(0.56, 0.58), htf.Point2D(0.53, 0.60), htf.Point2D(0.51, 0.63)
        return [h1, h2]

    if name == "ROCK":
        # Telunjuk (8) & Kelingking (20) lurus ke atas, Tengah (12) & Manis (16) mengepal
        h1 = fist(0.35, 0.68)
        h1[6], h1[7], h1[8] = htf.Point2D(0.32, 0.52), htf.Point2D(0.32, 0.45), htf.Point2D(0.32, 0.38)
        h1[18], h1[19], h1[20] = htf.Point2D(0.41, 0.53), htf.Point2D(0.42, 0.46), htf.Point2D(0.42, 0.40)
        return [h1]

    if name == "POINT":
        # Hanya telunjuk (8) lurus ke atas -> SPARKLES
        h1 = fist(0.40, 0.68)
        h1[6], h1[7], h1[8] = htf.Point2D(0.37, 0.51), htf.Point2D(0.37, 0.44), htf.Point2D(0.37, 0.36)
        return [h1]

    if name == "PEACE":
        # Telunjuk (8) & Tengah (12) membentuk V ke atas, Manis (16) & Kelingking (20) mengepal -> BLUR
        h1 = fist(0.42, 0.68)
        h1[6], h1[7], h1[8] = htf.Point2D(0.38, 0.51), htf.Point2D(0.36, 0.44), htf.Point2D(0.35, 0.37)
        h1[10], h1[11], h1[12] = htf.Point2D(0.43, 0.50), htf.Point2D(0.45, 0.43), htf.Point2D(0.46, 0.36)
        return [h1]

    return []


class HandTrackingUpgradeTests(unittest.TestCase):
    def test_six_gestures_classification(self) -> None:
        w, h = 1280, 720
        cases = {
            "NEUTRAL_OPEN": None,
            "THUMBS_DOWN": "RAIN",
            "LOVE": "LOVE",
            "ROCK": "DISCO",
            "THUMBS_UP": "FIREWORKS",
            "POINT": "SPARKLES",
            "PEACE": "BLUR",
        }
        for pose_name, expected in cases.items():
            pose = make_synthetic_pose(pose_name)
            got, center = htf.classify_gesture(pose, w, h)
            self.assertEqual(got, expected, f"Pose {pose_name}: ekspektasi {expected}, dapat {got}")
            if expected == "LOVE":
                self.assertIsNotNone(center)

    def test_dynamic_hd_resolutions(self) -> None:
        engine = htf.VisualFilterEngine(1280, 720)
        for w, h in ((1280, 720), (1920, 1080), (640, 480)):
            frame = np.full((h, w, 3), 140, dtype=np.uint8)
            mask = np.zeros((h, w), dtype=np.float32)
            mask[h // 4 : 3 * h // 4, w // 3 : 2 * w // 3] = 1.0
            out = htf.render_pipeline_frame(
                base_frame=frame,
                engine=engine,
                current_landmarks=make_synthetic_pose("ROCK"),
                active_filter="DISCO",
                love_center=None,
                fps_display=110,
                is_mirrored=False,
                dt=1.0 / 60.0,
                now=12.5,
                person_mask=mask,
            )
            self.assertEqual(out.shape, (h, w, 3))

    def test_disco_keeps_person_in_front_with_color_wash(self) -> None:
        w, h = 1280, 720
        engine = htf.VisualFilterEngine(w, h)
        # Buat pola garis tajam vertikal pada subjek di bagian bawah tengah (tempat grid disko berada)
        base = np.full((h, w, 3), 90, dtype=np.uint8)
        base[int(h * 0.55) : int(h * 0.90), int(w * 0.42) : int(w * 0.58)] = (130, 130, 130)
        base[int(h * 0.60) : int(h * 0.85), int(w * 0.48) : int(w * 0.52)] = (210, 210, 210)

        person_mask = np.zeros((h, w), dtype=np.float32)
        person_mask[int(h * 0.35) : int(h * 0.92), int(w * 0.38) : int(w * 0.62)] = 1.0

        out_with_seg = htf.render_pipeline_frame(
            base_frame=base.copy(),
            engine=engine,
            current_landmarks=make_synthetic_pose("ROCK"),
            active_filter="DISCO",
            love_center=None,
            fps_display=100,
            is_mirrored=False,
            dt=1.0 / 60.0,
            now=20.25,
            person_mask=person_mask,
        )

        # Subjek masih terlihat kontras (bagian terang > bagian abu sekitarnya), namun terkena warna lampu disko
        inner_patch = out_with_seg[int(h * 0.72) : int(h * 0.80), int(w * 0.49) : int(w * 0.51)].mean(axis=(0, 1))
        outer_patch = out_with_seg[int(h * 0.72) : int(h * 0.80), int(w * 0.43) : int(w * 0.45)].mean(axis=(0, 1))
        self.assertGreater(float(inner_patch.mean()), float(outer_patch.mean()) + 35.0)
        # Warna bukan lagi abu-abu murni B==G==R karena terkena bias lampu disko
        channel_spread = float(np.max(inner_patch) - np.min(inner_patch))
        self.assertGreater(channel_spread, 8.0)

    def test_fireworks_darkens_background_behind_person(self) -> None:
        w, h = 1280, 720
        engine = htf.VisualFilterEngine(w, h)
        base = np.full((h, w, 3), 180, dtype=np.uint8)
        person_mask = np.zeros((h, w), dtype=np.float32)
        person_mask[int(h * 0.30) : int(h * 0.95), int(w * 0.38) : int(w * 0.62)] = 1.0

        out = base
        for i in range(12):
            out = htf.render_pipeline_frame(
                base_frame=base.copy(),
                engine=engine,
                current_landmarks=make_synthetic_pose("THUMBS_UP"),
                active_filter="FIREWORKS",
                love_center=None,
                fps_display=100,
                is_mirrored=False,
                dt=1.0 / 60.0,
                now=50.0 + i * (1.0 / 60.0),
                person_mask=person_mask,
            )

        # Sudut latar yang jauh dari pusat kembang api meredup gelap, sementara wajah/badan tetap terang di depan
        bg_corner = float(out[80:140, 20:80].mean())
        fg_chest = float(out[int(h * 0.55) : int(h * 0.65), int(w * 0.46) : int(w * 0.54)].mean())
        self.assertLess(bg_corner, 125.0)
        self.assertGreater(fg_chest, bg_corner + 35.0)

    def test_sparkles_and_peace_blur_effects(self) -> None:
        w, h = 1280, 720
        engine = htf.VisualFilterEngine(w, h)
        # Pola papan catur tajam untuk menguji tingkat blur pada mode PEACE
        checker = np.indices((h, w)).sum(axis=0) // 24 % 2
        sharp_img = np.where(checker[..., None] == 1, 220, 40).astype(np.uint8)
        sharp_img = np.repeat(sharp_img, 3, axis=2)

        sharp_lap = float(cv2.Laplacian(sharp_img[: h - 60], cv2.CV_64F).var())

        blurred_out = sharp_img
        for i in range(20):
            blurred_out = htf.render_pipeline_frame(
                base_frame=sharp_img.copy(),
                engine=engine,
                current_landmarks=make_synthetic_pose("PEACE"),
                active_filter="BLUR",
                love_center=None,
                fps_display=120,
                is_mirrored=False,
                dt=1.0 / 60.0,
                now=80.0 + i * (1.0 / 60.0),
            )
        blur_lap = float(cv2.Laplacian(blurred_out[: h - 60], cv2.CV_64F).var())
        self.assertLess(blur_lap, sharp_lap * 0.08)

        # Saat gestur dilepas, ketajaman pulih penuh setelah transisi ease-out
        recovered = sharp_img
        for i in range(25):
            recovered = htf.render_pipeline_frame(
                base_frame=sharp_img.copy(),
                engine=engine,
                current_landmarks=[],
                active_filter=None,
                love_center=None,
                fps_display=120,
                is_mirrored=False,
                dt=1.0 / 60.0,
                now=81.0 + i * (1.0 / 60.0),
            )
        rec_lap = float(cv2.Laplacian(recovered[: h - 60], cv2.CV_64F).var())
        self.assertGreater(rec_lap, sharp_lap * 0.90)

        # Uji mode SPARKLES menghasilkan partikel bintang aktif
        person_mask = np.zeros((h, w), dtype=np.float32)
        cv2.circle(person_mask, (w // 2, h // 2), 180, 1.0, -1)
        for i in range(10):
            _ = htf.render_pipeline_frame(
                base_frame= np.full((h, w, 3), 100, dtype=np.uint8),
                engine=engine,
                current_landmarks=make_synthetic_pose("POINT"),
                active_filter="SPARKLES",
                love_center=None,
                fps_display=120,
                is_mirrored=False,
                dt=1.0 / 60.0,
                now=90.0 + i * (1.0 / 60.0),
                person_mask=person_mask,
            )
        self.assertGreater(len(engine.falling_stars), 5)

    def test_person_segmenter_loads_and_runs(self) -> None:
        seg = htf.AsyncPersonSegmenter()
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        mask = seg.segment_sync(blank)
        seg.close()
        self.assertEqual(mask.ndim, 2)
        self.assertTrue(0.0 <= float(mask.max()) <= 1.0)

    def test_base_frame_not_mutated_in_place(self) -> None:
        w, h = 640, 360
        engine = htf.VisualFilterEngine(w, h)
        original = np.full((h, w, 3), 123, dtype=np.uint8)
        shared_buf = original.copy()
        _ = htf.render_pipeline_frame(
            base_frame=shared_buf,
            engine=engine,
            current_landmarks=make_synthetic_pose("NEUTRAL_OPEN"),
            active_filter=None,
            love_center=None,
            fps_display=120,
            is_mirrored=False,
            dt=1.0 / 60.0,
            now=10.0,
        )
        # shared_buf yang dipakai thread AI tidak boleh ikut tercorat-coret oleh skeleton/HUD
        self.assertTrue(np.array_equal(shared_buf, original))

    def test_close_double_gestures_do_not_collide_with_love(self) -> None:
        w, h = 1280, 720

        def mirror_pair_close(single_pose: list[htf.Point2D], center_gap: float = 0.14, inward: bool = True) -> list[list[htf.Point2D]]:
            # Geser tangan kiri & tangan kanan berdekatan di depan dada (jempol/telunjuk menghadap ke dalam maupun luar)
            base_x = single_pose[0].x
            sign = -1.0 if inward else 1.0
            left_h = [htf.Point2D(0.50 - center_gap * 0.5 + sign * (p.x - base_x), p.y, p.z) for p in single_pose]
            right_h = [htf.Point2D(0.50 + center_gap * 0.5 - sign * (p.x - base_x), p.y, p.z) for p in single_pose]
            return [left_h, right_h]

        for inward in (True, False):
            for pose_name, expected in (
                ("PEACE", "BLUR"),
                ("ROCK", "DISCO"),
                ("POINT", "SPARKLES"),
                ("THUMBS_UP", "FIREWORKS"),
                ("THUMBS_DOWN", "RAIN"),
            ):
                pair = mirror_pair_close(make_synthetic_pose(pose_name)[0], center_gap=0.14, inward=inward)
                got, _ = htf.classify_gesture(pair, w, h)
                self.assertEqual(got, expected, f"Double {pose_name} (inward={inward}) salah terdeteksi sebagai {got}")

        # Pastikan gestur LOVE 🫶 asli (classic, segitiga lancip ^/v, C-heart pergelangan tinggi, dan Gen-Z) terdeteksi akurat
        got_love, center_love = htf.classify_gesture(make_synthetic_pose("LOVE"), w, h)
        self.assertEqual(got_love, "LOVE")
        self.assertIsNotNone(center_love)

        # Varian 2: Heart segitiga lancip (^ di atas, jari tengah-kelingking terlipat) - mirip @n4mkee
        tri_l = make_synthetic_pose("LOVE")[0]
        tri_r = make_synthetic_pose("LOVE")[1]
        tri_l[6], tri_l[7], tri_l[8] = htf.Point2D(0.43, 0.59), htf.Point2D(0.46, 0.55), htf.Point2D(0.49, 0.52)
        tri_r[6], tri_r[7], tri_r[8] = htf.Point2D(0.57, 0.59), htf.Point2D(0.54, 0.55), htf.Point2D(0.51, 0.52)
        got_tri, _ = htf.classify_gesture([tri_l, tri_r], w, h)
        self.assertEqual(got_tri, "LOVE", f"Varian Triangle Heart gagal: {got_tri}")

        # Varian 3: Classic C-heart pergelangan sejajar dada (seperti @nitasuwignyo)
        chw_l = [htf.Point2D(p.x, p.y, p.z) for p in make_synthetic_pose("LOVE")[0]]
        chw_r = [htf.Point2D(p.x, p.y, p.z) for p in make_synthetic_pose("LOVE")[1]]
        chw_l[0] = htf.Point2D(0.35, 0.61)
        chw_r[0] = htf.Point2D(0.65, 0.61)
        chw_l[4] = htf.Point2D(0.47, 0.74)
        chw_r[4] = htf.Point2D(0.53, 0.74)
        got_chw, _ = htf.classify_gesture([chw_l, chw_r], w, h)
        self.assertEqual(got_chw, "LOVE", f"Varian C-Heart pergelangan tinggi gagal: {got_chw}")

        # Varian 4: Hati agak renggang (jarak ujung jari ~1.25*scale akibat jitter MediaPipe saat tangan bersentuhan)
        wide_l = [htf.Point2D(p.x - 0.035, p.y, p.z) for p in tri_l]
        wide_r = [htf.Point2D(p.x + 0.035, p.y, p.z) for p in tri_r]
        got_wide, _ = htf.classify_gesture([wide_l, wide_r], w, h)
        self.assertEqual(got_wide, "LOVE", f"Varian Heart agak renggang gagal: {got_wide}")

        # Varian 5: Ujung jari & jempol sedikit bersilangan saat menyentuh rapat
        cross_l = [htf.Point2D(p.x, p.y, p.z) for p in tri_l]
        cross_r = [htf.Point2D(p.x, p.y, p.z) for p in tri_r]
        cross_l[4] = htf.Point2D(0.515, 0.76)
        cross_r[4] = htf.Point2D(0.485, 0.76)
        cross_l[8] = htf.Point2D(0.51, 0.52)
        cross_r[8] = htf.Point2D(0.49, 0.52)
        got_cross, _ = htf.classify_gesture([cross_l, cross_r], w, h)
        self.assertEqual(got_cross, "LOVE", f"Varian Heart bersilangan gagal: {got_cross}")

    def test_love_stabilizer_instant_and_resilient(self) -> None:
        stab = htf.GestureStabilizer(confirm_frames=2, hold_seconds=0.28)
        # Aktif langsung di frame pertama saat gestur LOVE terbentuk
        f1, c1 = stab.update("LOVE", (640, 420), 10.0)
        self.assertEqual(f1, "LOVE")
        self.assertEqual(c1, (640, 420))
        # Tahan mulus hingga 0.38s jika 1 tangan sempat terhalang/drop sesaat
        f2, _ = stab.update(None, None, 10.38)
        self.assertEqual(f2, "LOVE")
        # Baru padam setelah melewati grace period 0.45s
        f3, _ = stab.update(None, None, 10.50)
        self.assertIsNone(f3)

    def test_camera_read_latest_if_newer_zero_copy(self) -> None:
        cam = htf.AsyncCameraStream(0, "720p")
        cam._frame = np.full((10, 10, 3), 77, dtype=np.uint8)
        cam._frame_id = 42
        cam._status_msg = "OK"
        fr, fid, _ = cam.read_latest_if_newer(0)
        self.assertIsNotNone(fr)
        self.assertEqual(fid, 42)
        # Jika frame_id sama, tidak boleh menyalin buffer frame lagi
        fr_same, fid_same, _ = cam.read_latest_if_newer(42)
        self.assertIsNone(fr_same)
        self.assertEqual(fid_same, 42)

    def test_rain_and_love_render_passes(self) -> None:
        w, h = 640, 360
        engine = htf.VisualFilterEngine(w, h)
        base = np.full((h, w, 3), 110, dtype=np.uint8)
        out_rain = htf.render_pipeline_frame(
            base_frame=base.copy(),
            engine=engine,
            current_landmarks=make_synthetic_pose("THUMBS_DOWN"),
            active_filter="RAIN",
            love_center=None,
            fps_display=120,
            is_mirrored=False,
            dt=1.0 / 60.0,
            now=30.0,
        )
        out_love = htf.render_pipeline_frame(
            base_frame=base.copy(),
            engine=engine,
            current_landmarks=make_synthetic_pose("LOVE"),
            active_filter="LOVE",
            love_center=(w // 2, h // 2),
            fps_display=120,
            is_mirrored=False,
            dt=1.0 / 60.0,
            now=31.0,
        )
        self.assertEqual(out_rain.shape, (h, w, 3))
        self.assertEqual(out_love.shape, (h, w, 3))


if __name__ == "__main__":
    unittest.main()
