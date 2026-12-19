import sys
import tempfile
import unittest
from pathlib import Path

import torch
from anomalib.models import Patchcore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from onnx_patchcore import EmbeddingNet, export_onnx, knn_stage, make_session, map_stage


class TestOnnxPatchcoreStages(unittest.TestCase):
    def test_three_stage_parity_and_onnx_export(self):
        torch.manual_seed(0)
        model = Patchcore(backbone="resnet18", layers=["layer2", "layer3"]).cpu().eval()
        pm = model.model
        net = EmbeddingNet(pm).eval()

        # Populate a tiny synthetic memory bank (64 patches x 384 dims)
        sample = torch.randn(1, 3, 256, 256)
        with torch.inference_mode():
            emb = net(sample)
        pm.memory_bank = pm.reshape_embedding(emb)[:64].clone()

        test_x = torch.randn(1, 3, 256, 256)
        with torch.inference_mode():
            direct = pm(test_x)
            e_torch = net(test_x)
            s_stage, grid = knn_stage(pm, e_torch)
            m_stage = map_stage(pm, grid, test_x.shape[-2:])

        torch.testing.assert_close(s_stage.flatten(), direct.pred_score.flatten(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(m_stage, direct.anomaly_map, atol=1e-5, rtol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "backbone.onnx"
            export_onnx(net, sample.clone(), onnx_path)
            sess = make_session(onnx_path, threads=2)
            e_onnx = torch.from_numpy(sess.run(None, {"image": test_x.numpy()})[0])
            max_diff = float((e_torch - e_onnx).abs().max())
            self.assertLess(max_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
