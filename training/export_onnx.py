"""Export a fine-tuned checkpoint to the ONNX model PressReady ships: python export_onnx.py ft_best.pth out.onnx"""
import sys

import torch

from srvgg import SRVGGNetCompact

m = SRVGGNetCompact()
m.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True))
m.eval()
torch.onnx.export(m, torch.rand(1, 3, 64, 64), sys.argv[2], input_names=["input"], output_names=["output"],
                  dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "H", 3: "W"}}, opset_version=17, dynamo=False)
