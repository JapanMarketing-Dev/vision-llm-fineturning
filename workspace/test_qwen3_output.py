#!/usr/bin/env python3
"""Qwen3-VLの出力形式を確認するスクリプト"""

import os
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

# 設定
model_name = "Qwen/Qwen3-VL-8B-Instruct"
lora_path = "../outputs/qwen3_quick_test"
image_path = "../data/val_images/00910692_page-1.png"
key_query = "company name"

hf_token = os.environ.get("HF_TOKEN")

print("📥 モデルをロード...")
processor = AutoProcessor.from_pretrained(model_name, token=hf_token, trust_remote_code=True)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForImageTextToText.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    token=hf_token,
    trust_remote_code=True,
)

if os.path.exists(lora_path):
    print(f"📥 LoRAアダプターをロード: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)

model.eval()

# 推論
image = Image.open(image_path).convert("RGB")
prompt = f"このドキュメント画像から「{key_query}」に対応する値の位置を特定してください。バウンディングボックスを[x1, y1, x2, y2]形式で出力してください。座標は0-1000の正規化座標です。"

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
inputs = {k: v.to(model.device) for k, v in inputs.items()}

print("\n🔮 生成中...")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)

generated_text = processor.decode(outputs[0], skip_special_tokens=True)

print("\n" + "="*60)
print("📝 生成されたテキスト:")
print("="*60)
print(generated_text)
print("="*60)

# アシスタントの回答部分だけ抽出
if "assistant" in generated_text.lower():
    parts = generated_text.split("assistant")
    if len(parts) > 1:
        print("\n📌 アシスタント回答部分:")
        print(parts[-1])
