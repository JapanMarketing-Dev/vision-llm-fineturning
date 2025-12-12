#!/usr/bin/env python3
"""
VRD-IU Track B - Florence-2 Fine-tuning Script
===============================================
Florence-2をDocument Groundingタスクにファインチューニング。
bbox出力がネイティブ対応で高精度を実現。
"""

import os
import json
import ast
from pathlib import Path
from typing import Dict, List, Optional

import torch
import pandas as pd
from PIL import Image
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from tqdm import tqdm


def normalize_bbox_to_florence(bbox: List[float], img_width: int, img_height: int) -> str:
    """bboxを0-1000正規化してFlorence形式に変換"""
    x, y, w, h = bbox
    x1 = int((x / img_width) * 1000)
    y1 = int((y / img_height) * 1000)
    x2 = int(((x + w) / img_width) * 1000)
    y2 = int(((y + h) / img_height) * 1000)
    # Florence-2形式: <loc_x1><loc_y1><loc_x2><loc_y2>
    return f"<loc_{x1}><loc_{y1}><loc_{x2}><loc_{y2}>"


def create_training_samples(csv_path: str, image_dir: str, num_samples: int = 0) -> List[Dict]:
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
            bbox_str = normalize_bbox_to_florence(bbox, img_width, img_height)
            
            # Florence-2形式のプロンプト
            prompt = f"<CAPTION_TO_PHRASE_GROUNDING>{row['key_fix_text']}"
            answer = bbox_str
            
            samples.append({
                "image_path": image_path,
                "prompt": prompt,
                "answer": answer,
                "key_query": row['key_fix_text'],
            })
        except Exception as e:
            continue
    
    return samples


class Florence2DataCollator:
    """Florence-2用データコレーター"""
    
    def __init__(self, processor, max_length: int = 1024):
        self.processor = processor
        self.max_length = max_length
    
    def __call__(self, batch):
        images = []
        prompts = []
        answers = []
        
        for item in batch:
            image = Image.open(item["image_path"]).convert("RGB")
            images.append(image)
            prompts.append(item["prompt"])
            answers.append(item["answer"])
        
        # プロセッサで処理
        inputs = self.processor(
            text=prompts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        
        # ラベル作成（answer部分）
        labels = self.processor.tokenizer(
            answers,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        
        # 入力とラベルを結合
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # ラベルを追加
        label_ids = labels["input_ids"]
        label_ids[label_ids == self.processor.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": inputs["pixel_values"],
            "labels": label_ids,
        }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="data/train_dataframe.csv")
    parser.add_argument("--image-dir", default="data/train_images")
    parser.add_argument("--num-samples", type=int, default=0, help="0=全データ")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output-dir", default="outputs/florence2_lora")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    
    print("=" * 60)
    print("🌸 Florence-2 Fine-tuning for Document Grounding")
    print("=" * 60)
    
    model_name = "microsoft/Florence-2-base"
    
    # プロセッサ
    print("📥 プロセッサをロード...")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    
    # モデル
    print("📥 モデルをロード...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # LoRA設定
    print("🔧 LoRA設定...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"],
        lora_dropout=0.05,
        bias="none",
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
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        warmup_steps=100,
        logging_steps=50,
        save_steps=500,
        fp16=True,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=4,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=Florence2DataCollator(processor),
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
