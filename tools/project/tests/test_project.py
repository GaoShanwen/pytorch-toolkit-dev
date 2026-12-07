"""CPU regression tests; optional GPU end-to-end test via PROJECT_GPU_TEST=1."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from tools.project.utils import MODEL_DIR, REPO_ROOT, add_model_arguments, calibrate_depth, read_inputs


class InputTests(unittest.TestCase):
    def test_default_weights_are_repo_symlink(self):
        self.assertTrue(MODEL_DIR.is_symlink())
        for name in ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt"):
            self.assertTrue((MODEL_DIR / name).is_file(), name)
        parser = argparse.ArgumentParser()
        add_model_arguments(parser, export=True)
        args = parser.parse_args([])
        self.assertEqual(args.checkpoint, MODEL_DIR / "model.ckpt")

    def test_rgb_boxes_and_intrinsics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rgb.png"
            image = np.zeros((80, 100, 3), np.uint8)
            image[..., 0] = 200
            self.assertTrue(cv2.imwrite(str(path), image))
            args = argparse.Namespace(image=path, intrinsics=[100, 110, 50, 40], bbox=None)
            rgb, boxes, k = read_inputs(args)
            self.assertEqual(rgb[0, 0].tolist(), [0, 0, 200])
            self.assertEqual(boxes.tolist(), [[0, 0, 100, 80]])
            self.assertEqual(float(k[1, 1]), 110)
            args.bbox = [[0, 0, 101, 80]]
            with self.assertRaises(ValueError):
                read_inputs(args)
            args.bbox = None
            args.intrinsics[0] = float("nan")
            with self.assertRaises(ValueError):
                read_inputs(args)

    def test_direct_and_module_cli(self):
        for module in ("tools.project.infer", "tools.deploy.convert"):
            for command in ([sys.executable, str(REPO_ROOT / (module.replace('.', '/') + '.py')), "--help"],
                            [sys.executable, "-m", module, "--help"]):
                result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


class DepthTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[10:70, 10:70]
        z = np.full(x.size, 2.0)
        vertices = np.stack(((x.ravel() - 40) * z / 100, (y.ravel() - 40) * z / 100, z), -1)
        translation = np.array([0.1, -0.1, 0.2])
        self.person = {"pred_vertices": vertices - translation, "pred_cam_t": translation,
                       "pred_keypoints_3d": vertices[:70] - translation,
                       "pred_joint_coords": vertices[:127] - translation}
        self.k = np.array([[100, 0, 40], [0, 100, 40], [0, 0, 1]])

    def test_scale_preserves_projection_and_scales_all_points(self):
        before = copy.deepcopy(self.person)
        result = calibrate_depth(self.person, np.full((80, 80), 3.0, np.float32), self.k)
        self.assertTrue(result["applied"])
        self.assertAlmostEqual(result["rho"], 1.5)
        for key in before:
            np.testing.assert_allclose(self.person[key], before[key] * 1.5, atol=1e-6)
        a = before["pred_vertices"] + before["pred_cam_t"]
        b = self.person["pred_vertices"] + self.person["pred_cam_t"]
        np.testing.assert_allclose(a[:, :2] / a[:, 2:], b[:, :2] / b[:, 2:], atol=1e-6)

    def test_bad_depth_leaves_predictions_unchanged(self):
        for value in (0, np.nan, np.inf, 100):
            person = copy.deepcopy(self.person)
            result = calibrate_depth(person, np.full((80, 80), value, np.float32), self.k)
            self.assertFalse(result["applied"])
            for key in self.person:
                np.testing.assert_array_equal(person[key], self.person[key])

    def test_nearest_surface_only(self):
        # Identical projected pixels from the back surface must not bias rho.
        person = copy.deepcopy(self.person)
        front = person["pred_vertices"] + person["pred_cam_t"]
        person["pred_vertices"] = np.concatenate((front, front * 2)) - person["pred_cam_t"]
        result = calibrate_depth(person, np.full((80, 80), 3.0, np.float32), self.k)
        self.assertTrue(result["applied"])
        self.assertAlmostEqual(result["rho"], 1.5)


@unittest.skipUnless(os.environ.get("PROJECT_GPU_TEST") == "1", "set PROJECT_GPU_TEST=1 to export/build/infer on GPU")
class GPUIntegrationTests(unittest.TestCase):
    def test_backbone_export_and_three_backends(self):
        output = REPO_ROOT / "output/project_validation"
        output.mkdir(parents=True, exist_ok=True)
        image = Path(os.environ.get("PROJECT_TEST_IMAGE", str(Path.home() / "workspace/Fast-SAM-3D-Body/notebook/images/dancing.jpg")))
        bgr = cv2.imread(str(image))
        self.assertIsNotNone(bgr)
        h, w = bgr.shape[:2]
        depth = np.full((h, w), 2000, np.uint16)
        self.assertTrue(cv2.imwrite(str(output / "depth_mm.png"), depth))
        np.save(output / "depth_m.npy", depth.astype(np.float32) * 0.001)
        common = ["--image", str(image), "--intrinsics", "1000", "1000", str(w / 2), str(h / 2)]

        def run(entry, args):
            result = subprocess.run([sys.executable, str(REPO_ROOT / f"tools/project/{entry}.py"), *args],
                                    cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (output / f"{entry}_{len(list(output.glob('*.log')))}.log").write_text(result.stdout)
            self.assertEqual(result.returncode, 0, result.stdout[-6000:])

        # No --components argument: verify the requested backbone-only default.
        artifacts = output / "backbone"
        run("convert", ["--all", *common, "--output", str(artifacts), "--max-batch", "3", "--precision", "fp16"])
        manifest = json.loads((artifacts / "manifest.json").read_text())
        self.assertEqual([g["kind"] for g in manifest["graphs"]], ["dinov3"])
        meshes = {}
        for backend in ("torch", "onnx", "trt"):
            target = output / backend
            depth_args = ["--depth", str(output / "depth_m.npy"), "--depth-scale", "1"] if backend == "onnx" else ["--depth", str(output / "depth_mm.png")]
            run("infer", [*common, *depth_args, "--backend", backend, "--artifacts", str(artifacts), "--output", str(target)])
            result = json.loads((target / "result.json").read_text())
            self.assertEqual(len(result["persons"]), 1)
            with np.load(target / "person_000.npz") as data:
                mesh = data["vertices_camera_m"]
                self.assertEqual(mesh.shape, (18439, 3))
                self.assertEqual(data["keypoints_camera_m"].shape, (70, 3))
                self.assertTrue(np.isfinite(mesh).all())
                meshes[backend] = mesh.copy()
            self.assertIsNotNone(cv2.imread(str(target / "overlay.jpg")))
        errors = {}
        for backend in ("onnx", "trt"):
            difference = np.abs(meshes[backend] - meshes["torch"])
            errors[backend] = {"max_m": float(difference.max()), "mean_m": float(difference.mean())}
            self.assertLess(float(difference.max()), 0.01)
        (output / "comparison.json").write_text(json.dumps(errors, indent=2))
        print(json.dumps(errors), flush=True)


if __name__ == "__main__":
    unittest.main()
