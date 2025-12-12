#!/usr/bin/env python3
"""
VRD-IU Track B - Qwen3-VL LoRA Fine-tuning Script
=================================================
Qwen3-VL-7B-Instructをドキュメントグラウンディングタスク用に
LoRAでファインチューニングするスクリプト。
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import torch
from PIL import Image
from datasets import Dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# ==============================================================================
# Configuration
# ==============================================================================
CONFIG = {
    # Model settings
    "model_name": os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-VL-7B-Instruct"),
    "use_4bit": True,
    "max_seq_length": 2048,
    
    # LoRA settings
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    
    # Training settings
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4,
    "num_train_epochs": 3,
    "warmup_ratio": 0.1,
    "logging_steps": 10,
    "save_steps": 500,
    "save_total_limit": 3,
    
    # Data settings
    "train_data_path": "/data/processed/train_conversations.jsonl",
    "val_data_path": "/data/processed/val_conversations.jsonl",
    "output_dir": "/outputs",
}


def setup_environment():
    """環境をセットアップ"""
    print("=" * 60)
    print("🔧 環境セットアップ")
    print("=" * 60)
    
    # HF Token確認
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        print("✅ HF_TOKEN が設定されています")
    else:
        print("⚠️ HF_TOKEN が設定されていません")
    
    # GPU確認
    if torch.cuda.is_available():
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✅ GPU メモリ: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    else:
        print("⚠️ GPUが検出されませんでした（CPUモードで実行）")
    
    return hf_token


def load_model_and_processor(config: Dict, hf_token: Optional[str] = None):
    """モデルとプロセッサをロード"""
    print("\n" + "=" * 60)
    print("📥 モデルのロード")
    print("=" * 60)
    
    model_name = config["model_name"]
    print(f"モデル: {model_name}")
    
    # プロセッサをロード
    processor = AutoProcessor.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True,
    )
    
    # パディングトークンを設定
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    
    # 量子化設定
    if config["use_4bit"] and torch.cuda.is_available():
        print("✅ 4bit量子化を使用")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            token=hf_token,
            trust_remote_code=True,
        )
        
        # 量子化モデル用にLoRA準備
        model = prepare_model_for_kbit_training(model)
    else:
        print("✅ フル精度で読み込み")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
            trust_remote_code=True,
        )
    
    print(f"✅ モデルをロードしました")
    
    # LoRA設定
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["target_modules"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, processor


def load_dataset(data_path: str) -> Dataset:
    """データセットをロード"""
    print(f"\n📥 データセットをロード: {data_path}")
    
    samples = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    
    dataset = Dataset.from_list(samples)
    print(f"✅ {len(dataset)} サンプルをロード")
    
    return dataset


class VRDIUDataCollator:
    """VRD-IU用のデータコレーター"""
    
    def __init__(self, processor, max_length: int = 2048):
        self.processor = processor
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict]) -> Dict:
        """バッチを処理"""
        images = []
        texts = []
        
        for item in batch:
            messages = item["messages"]
            
            # 画像を取得
            image_path = None
            for msg in messages:
                if msg["role"] == "user":
                    content = msg["content"]
                    if isinstance(content, list):
                        for c in content:
                            if isinstance(c, dict) and c.get("type") == "image":
                                image_path = c.get("image")
                                break
            
            if image_path and os.path.exists(image_path):
                try:
                    image = Image.open(image_path).convert("RGB")
                    images.append(image)
                except Exception as e:
                    print(f"Warning: Failed to load image {image_path}: {e}")
                    # ダミー画像を作成
                    images.append(Image.new("RGB", (224, 224), color="white"))
            else:
                # ダミー画像を作成
                images.append(Image.new("RGB", (224, 224), color="white"))
            
            # テキストを構築
            text_parts = []
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                
                if role == "system":
                    text_parts.append(f"<|im_start|>system\n{content}<|im_end|>")
                elif role == "user":
                    if isinstance(content, list):
                        user_text = ""
                        for c in content:
                            if isinstance(c, dict) and c.get("type") == "text":
                                user_text += c.get("text", "")
                        text_parts.append(f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{user_text}<|im_end|>")
                    else:
                        text_parts.append(f"<|im_start|>user\n{content}<|im_end|>")
                elif role == "assistant":
                    text_parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
            
            texts.append("\n".join(text_parts))
        
        # プロセッサで処理
        try:
            inputs = self.processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
        except Exception as e:
            print(f"Warning: Processor error: {e}")
            # フォールバック
            inputs = self.processor.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
        
        # labelsを設定
        inputs["labels"] = inputs["input_ids"].clone()
        
        return inputs


def train(model, processor, train_dataset, val_dataset, config: Dict):
    """モデルをトレーニング"""
    print("\n" + "=" * 60)
    print("🚀 トレーニング開始")
    print("=" * 60)
    
    # データコレーター
    data_collator = VRDIUDataCollator(processor, max_length=config["max_seq_length"])
    
    # トレーニング引数
    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        save_total_limit=config["save_total_limit"],
        evaluation_strategy="steps",
        eval_steps=config["save_steps"],
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # GPUメモリ統計
    if torch.cuda.is_available():
        gpu_stats = torch.cuda.get_device_properties(0)
        start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
        max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
        print(f"GPU: {gpu_stats.name}")
        print(f"使用中メモリ: {start_gpu_memory} GB")
        print(f"最大メモリ: {max_memory} GB")
    
    # トレーニング実行
    print("\n🏃 トレーニング実行中...")
    trainer.train()
    
    print("\n✅ トレーニング完了")
    
    return trainer


def save_model(model, processor, config: Dict):
    """モデルを保存"""
    print("\n" + "=" * 60)
    print("💾 モデルの保存")
    print("=" * 60)
    
    output_dir = Path(config["output_dir"])
    
    # LoRAアダプターを保存
    lora_output_dir = output_dir / "lora_adapter"
    model.save_pretrained(str(lora_output_dir))
    processor.save_pretrained(str(lora_output_dir))
    
    print(f"✅ LoRAアダプターを保存: {lora_output_dir}")
    
    # メタデータを保存
    metadata = {
        "base_model": config["model_name"],
        "lora_r": config["lora_r"],
        "lora_alpha": config["lora_alpha"],
        "target_modules": config["target_modules"],
        "trained_at": datetime.now().isoformat(),
        "task": "VRD-IU Track B - Form Key Information Localization",
    }
    
    with open(lora_output_dir / "training_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"✅ メタデータを保存: {lora_output_dir / 'training_metadata.json'}")


def main():
    """メイン処理"""
    parser = argparse.ArgumentParser(description="VRD-IU Track B Fine-tuning")
    parser.add_argument("--model", type=str, default=CONFIG["model_name"], help="ベースモデル名")
    parser.add_argument("--epochs", type=int, default=CONFIG["num_train_epochs"], help="エポック数")
    parser.add_argument("--batch-size", type=int, default=CONFIG["per_device_train_batch_size"], help="バッチサイズ")
    parser.add_argument("--learning-rate", type=float, default=CONFIG["learning_rate"], help="学習率")
    parser.add_argument("--lora-r", type=int, default=CONFIG["lora_r"], help="LoRA rank")
    parser.add_argument("--train-data", type=str, default=CONFIG["train_data_path"], help="トレーニングデータパス")
    parser.add_argument("--val-data", type=str, default=CONFIG["val_data_path"], help="バリデーションデータパス")
    parser.add_argument("--output-dir", type=str, default=CONFIG["output_dir"], help="出力ディレクトリ")
    parser.add_argument("--no-4bit", action="store_true", help="4bit量子化を無効化")
    args = parser.parse_args()
    
    # 設定を更新
    config = CONFIG.copy()
    config["model_name"] = args.model
    config["num_train_epochs"] = args.epochs
    config["per_device_train_batch_size"] = args.batch_size
    config["learning_rate"] = args.learning_rate
    config["lora_r"] = args.lora_r
    config["train_data_path"] = args.train_data
    config["val_data_path"] = args.val_data
    config["output_dir"] = args.output_dir
    config["use_4bit"] = not args.no_4bit
    
    print("=" * 60)
    print("🦥 VRD-IU Track B - Qwen3-VL Fine-tuning")
    print("=" * 60)
    print(f"モデル: {config['model_name']}")
    print(f"エポック数: {config['num_train_epochs']}")
    print(f"バッチサイズ: {config['per_device_train_batch_size']}")
    print(f"学習率: {config['learning_rate']}")
    print(f"LoRA rank: {config['lora_r']}")
    print(f"出力先: {config['output_dir']}")
    print("=" * 60)
    
    # 1. 環境セットアップ
    hf_token = setup_environment()
    
    # 2. モデルロード
    model, processor = load_model_and_processor(config, hf_token)
    
    # 3. データセットロード
    train_dataset = load_dataset(config["train_data_path"])
    val_dataset = load_dataset(config["val_data_path"])
    
    # 4. トレーニング
    trainer = train(model, processor, train_dataset, val_dataset, config)
    
    # 5. モデル保存
    save_model(model, processor, config)
    
    print("\n" + "=" * 60)
    print("🎉 ファインチューニング完了！")
    print("=" * 60)
    print(f"出力先: {config['output_dir']}")


if __name__ == "__main__":
    main()
