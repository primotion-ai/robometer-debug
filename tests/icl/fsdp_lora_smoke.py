"""Real FSDP/meta-loading/adapter export/resume test using a tiny backbone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from transformers import AutoProcessor
from accelerate import init_empty_weights
from contextlib import nullcontext
from test_lora import TinyLoRABackbone
from robometer.icl_progress import train
from robometer.icl_progress.model import ICLProgressModel
from robometer.icl_progress.lora import attach_lora


def tiny_load(cfg):
    processor = AutoProcessor.from_pretrained('/mnt/base_model/Qwen3-VL-4B-Instruct', local_files_only=True)
    meta = torch.distributed.is_initialized() and torch.distributed.get_rank() != 0
    with init_empty_weights() if meta else nullcontext():
        backbone = TinyLoRABackbone(len(processor.tokenizer))
    backbone = attach_lora(backbone, cfg.lora)
    return ICLProgressModel(backbone, 8), processor


train.load_model = tiny_load
train.main()
