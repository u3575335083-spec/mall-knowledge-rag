"""Local CPU captions from a SmolVLM (Idefics3) checkpoint, without remote code."""
import base64
import os
import re
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

from PIL import Image

_LOCK = Lock()


@lru_cache(maxsize=1)
def _load(directory):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = Path(directory).expanduser()
    if not path.is_dir():
        raise ValueError("VLM_LOCAL_PATH 必须是已下载的本地模型目录。")
    opts = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(path, **opts)
    model = AutoModelForImageTextToText.from_pretrained(
        path, use_safetensors=True, **opts).float().eval()
    return processor, model


def caption(data_url):
    """Receive the sanitized, bounded data URL produced by pdf_ingest."""
    header, sep, payload = data_url.partition(",")
    if (not sep or not re.fullmatch(r"data:image/(jpeg|png);base64", header)
            or len(payload) > 12 * 1024 * 1024):
        raise ValueError("本地视觉模型仅接受受限的 PNG 或 JPEG。")
    with Image.open(BytesIO(base64.b64decode(payload, validate=True)),
                    formats=("PNG", "JPEG")) as image:
        if image.width * image.height > 12_000_000:
            raise ValueError("图像像素过多。")
        rgb = image.convert("RGB")
        rgb.thumbnail((1024, 1024))
    import torch
    with _LOCK, torch.inference_mode():
        processor, model = _load(os.environ["VLM_LOCAL_PATH"])
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text":
             "Read the text in this image. Transcribe the visible words and numbers exactly."}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=prompt, images=[rgb], return_tensors="pt",
                           size={"longest_edge": 1024})
        result = model.generate(**inputs, do_sample=False, max_new_tokens=120)
        generated = result[0, inputs["input_ids"].shape[1]:]
        if len(generated) >= 120 and int(generated[-1]) != processor.tokenizer.eos_token_id:
            raise ValueError("本地图像说明达到生成上限，请拆分图片后重试。")
        answer = processor.decode(generated, skip_special_tokens=True)
    answer = " ".join(answer.split())
    if not answer or len(answer) > 2048 or "\0" in answer:
        raise ValueError("本地视觉模型没有返回有效文字。")
    return answer
