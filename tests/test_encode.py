"""Unit tests cho src/encode.py (P4) sử dụng ảnh RGB tổng hợp và mock CLIP trên CPU."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import encode as enc  # noqa: E402
import evaluate as ev  # noqa: E402


class _MockCLIPModel:
    """Mock OpenAI CLIP model tất định, xuất tensor (B, 512) float32 trên CPU."""

    def encode_image(self, tensor: torch.Tensor) -> torch.Tensor:
        b = tensor.shape[0]
        # Tạo vector tất định khác 0 dựa trên tổng pixel từng ảnh
        seeds = tensor.view(b, -1).mean(dim=1, keepdim=True)
        idx = torch.arange(1, 513, dtype=torch.float32, device=tensor.device).unsqueeze(0)
        return torch.sin(seeds * idx + idx * 0.13) + 1.5

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        seeds = tokens.float().mean(dim=1, keepdim=True)
        idx = torch.arange(1, 513, dtype=torch.float32, device=tokens.device).unsqueeze(0)
        return torch.cos(seeds * idx + idx * 0.07) + 1.5


def _mock_preprocess(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.resize((32, 32)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _make_fake_clip_module() -> types.ModuleType:
    mod = types.ModuleType("clip")

    def tokenize(prompts: list[str]) -> torch.Tensor:
        rows = []
        for p in prompts:
            vals = [float(ord(ch)) for ch in p[:32]]
            vals += [0.0] * (32 - len(vals))
            rows.append(vals)
        return torch.tensor(rows, dtype=torch.long)

    mod.tokenize = tokenize  # type: ignore[attr-defined]
    return mod


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _save_banded_rgb(path: Path, width: int = 64, height: int = 80, bottom_band_px: int = 20) -> None:
    """Tạo ảnh RGB có phần thân màu đỏ (200,10,10) và dải đáy 20px màu xanh dương (10,10,240)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[: height - bottom_band_px, :, :] = (200, 10, 10)
    arr[height - bottom_band_px :, :, :] = (10, 10, 240)
    Image.fromarray(arr, mode="RGB").save(path)


class TestEncode(unittest.TestCase):
    def test_crop_bottom_20px_for_aircraft_and_no_crop_for_others(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_path = root / "data" / "sample.png"
            _save_banded_rgb(img_path, width=64, height=80, bottom_band_px=20)

            # fgvc_aircraft: crop_bottom_px=20 -> còn 64x60, toàn bộ dải xanh dương ở đáy bị cắt
            ac_reader = enc.UnifiedImageReader(root=root, data_dir=root / "data", crop_bottom_px=20)
            ac_img = ac_reader.read_rgb("data/sample.png")
            self.assertEqual(ac_img.size, (64, 60))
            ac_arr = np.asarray(ac_img)
            self.assertTrue(np.all(ac_arr[:, :, 0] == 200))
            self.assertTrue(np.all(ac_arr[:, :, 2] == 10))

            # cifar10 / flowers102: crop_bottom_px=0 -> giữ nguyên 64x80 và còn dải đáy
            plain_reader = enc.UnifiedImageReader(root=root, data_dir=root / "data", crop_bottom_px=0)
            plain_img = plain_reader.read_rgb("data/sample.png")
            self.assertEqual(plain_img.size, (64, 80))
            plain_arr = np.asarray(plain_img)
            self.assertTrue(np.all(plain_arr[-20:, :, 2] == 240))

    def test_encode_main_aircraft_and_cifar10_outputs_validate_and_align(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            splits_dir = root / "splits"

            # 1. Tạo dataset giả lập fgvc_aircraft (3 variant -> 2 family -> 2 manufacturer)
            v_names = ["737-200", "737-300", "A320"]
            f_names = ["Boeing 737", "A320"]
            m_names = ["Boeing", "Airbus"]
            ac_splits = splits_dir / "fgvc_aircraft"
            ac_splits.mkdir(parents=True, exist_ok=True)
            (ac_splits / "aircraft_hierarchy.json").write_text(
                json.dumps(
                    {
                        "levels": {
                            "variant": {"classes": v_names},
                            "family": {"classes": f_names},
                            "manufacturer": {"classes": m_names},
                        },
                        "parent_map_name": {
                            "variant_to_family": {"737-200": "Boeing 737", "737-300": "Boeing 737", "A320": "A320"},
                            "family_to_manufacturer": {"Boeing 737": "Boeing", "A320": "Airbus"},
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            ac_fields = [
                "image_id", "rel_path", "variant_id", "variant_name",
                "family_id", "family_name", "manufacturer_id", "manufacturer_name",
            ]
            # Ghi ngược thứ tự image_id để kiểm chứng encode.py sắp xếp nhất quán
            ac_rows = [
                {
                    "image_id": "ac_003", "rel_path": "ac/ac_003.png",
                    "variant_id": 2, "variant_name": "A320",
                    "family_id": 1, "family_name": "A320",
                    "manufacturer_id": 1, "manufacturer_name": "Airbus",
                },
                {
                    "image_id": "ac_001", "rel_path": "ac/ac_001.png",
                    "variant_id": 0, "variant_name": "737-200",
                    "family_id": 0, "family_name": "Boeing 737",
                    "manufacturer_id": 0, "manufacturer_name": "Boeing",
                },
                {
                    "image_id": "ac_002", "rel_path": "ac/ac_002.png",
                    "variant_id": 1, "variant_name": "737-300",
                    "family_id": 0, "family_name": "Boeing 737",
                    "manufacturer_id": 0, "manufacturer_name": "Boeing",
                },
            ]
            for r in ac_rows:
                _save_banded_rgb(data_dir / r["rel_path"], width=64, height=80, bottom_band_px=20)
            _write_csv(ac_splits / "test.csv", ac_fields, ac_rows)

            # 2. Tạo dataset giả lập cifar10 (2 lớp)
            c10_rows = [
                {"image_id": "c10_b", "path": "c10/b.png", "label": 1, "class_name": "automobile", "split": "test"},
                {"image_id": "c10_a", "path": "c10/a.png", "label": 0, "class_name": "airplane", "split": "test"},
            ]
            for r in c10_rows:
                _save_banded_rgb(data_dir / r["path"], width=32, height=32, bottom_band_px=0)
            _write_csv(splits_dir / "cifar10.csv", ["image_id", "path", "label", "class_name", "split"], c10_rows)

            # 3. Tạo prompts.yaml khớp classnames_hash
            prompts_cfg = {
                "version": "1.0",
                "logit_scale": 100.0,
                "backbone": "ViT-B/32",
                "datasets": {
                    "fgvc_aircraft": {
                        "group": "fine",
                        "default_level": "variant",
                        "crop_bottom_px": 20,
                        "levels": {
                            "variant": {
                                "primary_prompt_id": "p_aircraft_variant",
                                "classnames_hash": enc.sha256_lines(v_names),
                                "prompts": {"p_aircraft_variant": {"role": "primary", "template": "a photo of a {class}."}},
                            },
                            "family": {
                                "primary_prompt_id": "p_aircraft_family",
                                "classnames_hash": enc.sha256_lines(f_names),
                                "prompts": {"p_aircraft_family": {"role": "primary", "template": "a photo of a {class}."}},
                            },
                            "manufacturer": {
                                "primary_prompt_id": "p_aircraft_manufacturer",
                                "classnames_hash": enc.sha256_lines(m_names),
                                "prompts": {"p_aircraft_manufacturer": {"role": "primary", "template": "aircraft by {class}."}},
                            },
                        },
                    },
                    "cifar10": {
                        "group": "coarse",
                        "default_level": "default",
                        "levels": {
                            "default": {
                                "primary_prompt_id": "p_coarse_default",
                                "classnames_hash": enc.sha256_lines(["airplane", "automobile"]),
                                "prompts": {"p_coarse_default": {"role": "primary", "template": "a photo of a {class}."}},
                            }
                        },
                    },
                },
            }
            prompts_path = root / "configs" / "prompts.yaml"
            prompts_path.parent.mkdir(parents=True, exist_ok=True)
            prompts_path.write_text(yaml.safe_dump(prompts_cfg, sort_keys=False), encoding="utf-8")

            fake_clip = _make_fake_clip_module()
            fake_model = _MockCLIPModel()

            with (
                mock.patch.dict(sys.modules, {"clip": fake_clip}),
                mock.patch.object(enc, "load_clip_model", return_value=(fake_model, _mock_preprocess, "fake_sha256")),
            ):
                for ds in ("fgvc_aircraft", "cifar10"):
                    argv = [
                        "encode.py",
                        "--root", str(root),
                        "--data-dir", str(data_dir),
                        "--prompts", str(prompts_path),
                        "--dataset", ds,
                        "--splits", "test",
                        "--device", "cpu",
                        "--batch-size", "2",
                    ]
                    with mock.patch.object(sys, "argv", argv):
                        rc = enc.main()
                    self.assertEqual(rc, 0)

            # Kiểm chứng toàn bộ thư mục features/ bằng evaluate.validate_features_dir()
            reports = ev.validate_features_dir(root / "features", expected_dim=512, l2_tolerance=1e-4)
            self.assertEqual(len(reports), 6)  # 2 test.npz + 3 text Aircraft + 1 text CIFAR-10

            # Kiểm chứng thứ tự image_id & 3 tầng nhãn fgvc_aircraft
            with np.load(root / "features" / "fgvc_aircraft" / "test.npz", allow_pickle=False) as d:
                self.assertEqual(d["image_id"].tolist(), ["ac_001", "ac_002", "ac_003"])
                self.assertEqual(d["y"].tolist(), [0, 1, 2])
                self.assertEqual(d["y_variant"].tolist(), [0, 1, 2])
                self.assertEqual(d["y_family"].tolist(), [0, 0, 1])
                self.assertEqual(d["y_manufacturer"].tolist(), [0, 0, 1])
                self.assertEqual(d["X"].dtype, np.float32)
                self.assertEqual(d["X"].shape, (3, 512))

            # Kiểm chứng thứ tự image_id & nhãn cifar10
            with np.load(root / "features" / "cifar10" / "test.npz", allow_pickle=False) as d:
                self.assertEqual(d["image_id"].tolist(), ["c10_a", "c10_b"])
                self.assertEqual(d["y"].tolist(), [0, 1])

            # Kiểm chứng metadata & feature_inputs.json
            ac_meta = json.loads((root / "features" / "fgvc_aircraft" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(ac_meta["crop_bottom_px"], 20)
            self.assertEqual(ac_meta["dim"], 512)
            self.assertEqual(ac_meta["dtype"], "float32")
            self.assertIn("test", ac_meta["image_files"])
            self.assertIn("variant:p_aircraft_variant", ac_meta["text_files"])

            c10_meta = json.loads((root / "features" / "cifar10" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(c10_meta["crop_bottom_px"], 0)
            c10_inputs = json.loads((root / "features" / "cifar10" / "feature_inputs.json").read_text(encoding="utf-8"))
            self.assertEqual(c10_inputs["splits"]["test"]["image_ids"], ["c10_a", "c10_b"])

    def test_missing_image_and_invalid_feature_validation_raise_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reader = enc.UnifiedImageReader(root=root, data_dir=root / "data", crop_bottom_px=0)
            with self.assertRaises(FileNotFoundError):
                reader.read_rgb("data/does_not_exist.jpg")

        # Kiểm định lỗi định dạng trong validate_l2_features
        with self.assertRaises(AssertionError):
            enc.validate_l2_features(np.ones((2, 512), dtype=np.float64))  # sai dtype
        with self.assertRaises(AssertionError):
            enc.validate_l2_features(np.ones((2, 256), dtype=np.float32))  # sai dim
        with self.assertRaises(AssertionError):
            enc.validate_l2_features(np.empty((0, 512), dtype=np.float32))  # rỗng
        with self.assertRaises(AssertionError):
            enc.validate_l2_features(np.ones((2, 512), dtype=np.float32))  # chưa chuẩn hóa L2
        bad = np.zeros((2, 512), dtype=np.float32)
        bad[0, 0] = np.nan
        with self.assertRaises(AssertionError):
            enc.validate_l2_features(bad)  # chứa NaN


if __name__ == "__main__":
    unittest.main()
