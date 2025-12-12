#!/usr/bin/env python3
"""
VRD-IU Track B - Quick Fine-tuning Script (Qwen3-VL)
=====================================================
Qwen3-VL-7B-Instructを使用したファインチューニングスクリプト。
"""

import os
import json
import ast
from pathlib import Path

import torch
import pandas as pd
from PIL import Image
from datasets import Dataset
from transformers import (
    AutoModelForImageTextToText,  # Qwen3-VL用
    AutoProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from tqdm import tqdm

# デフォルトモデル（Qwen3-VL-8Bを使用）
DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def normalize_bbox(bbox, img_width, img_height):
    """ピクセル座標を0-1000正規化座標に変換"""
    x, y, w, h = bbox
    x1 = int((x / img_width) * 1000)
    y1 = int((y / img_height) * 1000)
    x2 = int(((x + w) / img_width) * 1000)
    y2 = int(((y + h) / img_height) * 1000)
    return [x1, y1, x2, y2]


def create_training_samples(csv_path, image_dir, num_samples=100):
    """トレーニングサンプルを作成"""
    df = pd.read_csv(csv_path)
    if num_samples > 0:
        df = df.head(num_samples)
    
    samples = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="データ準備"):
        image_path = os.path.join(image_dir, row['file'])
        if not os.path.exists(image_path):
            continue
        
        try:
            with Image.open(image_path) as img:
                img_width, img_height = img.size
            
            bbox = ast.literal_eval(row['label(bbox)'])
            normalized = normalize_bbox(bbox, img_width, img_height)
            
            # プロンプトと回答を構築
            prompt = f"このドキュメント画像から「{row['key_fix_text']}」に対応する値の位置を特定してください。"
            answer = json.dumps({"bbox_2d": normalized, "label": row['key_fix_text']}, ensure_ascii=False)
            
            samples.append({
                "image_path": image_path,
                "prompt": prompt,
                "answer": answer,
            })
        except Exception as e:
            continue
    
    return samples


class VRDIUDataCollator:
    """データコレーター"""
    
    def __init__(self, processor):
        self.processor = processor
    
    def __call__(self, batch):
        images = []
        texts = []
        
        for item in batch:
            image = Image.open(item["image_path"]).convert("RGB")
            images.append(image)
            
            # チャット形式のテキスト
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": item["prompt"]},
                ]},
                {"role": "assistant", "content": item["answer"]},
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False)
            texts.append(text)
        
        # プロセッサで処理
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )
        
        inputs["labels"] = inputs["input_ids"].clone()
        
        return inputs


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="data/train_dataframe.csv")
    parser.add_argument("--image-dir", default="data/train_images")
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/quick_lora")
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 Quick Fine-tuning (Qwen3-VL)")
    print("=" * 60)
    
    model_name = DEFAULT_MODEL
    hf_token = os.environ.get("HF_TOKEN")
    
    print(f"📦 モデル: {model_name}")
    
    # プロセッサ
    processor = AutoProcessor.from_pretrained(model_name, token=hf_token, trust_remote_code=True)
    
    # モデル
    print("📥 モデルをロード...")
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
    
    # LoRA準備
    model = prepare_model_for_kbit_training(model)
    
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # データ準備
    print("📦 データ準備...")
    samples = create_training_samples(args.train_csv, args.image_dir, args.num_samples)
    print(f"   {len(samples)} サンプル")
    
    dataset = Dataset.from_list(samples)
    
    # トレーニング
    print("🏃 トレーニング開始...")
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=10,
        logging_steps=10,
        save_steps=100,
        bf16=True,
        remove_unused_columns=False,
        report_to="none",
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=VRDIUDataCollator(processor),
    )
    
    trainer.train()
    
    # 保存
    print("💾 保存...")
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    
    print("✅ 完了!")
    print(f"   出力: {args.output_dir}")


if __name__ == "__main__":
    main()
