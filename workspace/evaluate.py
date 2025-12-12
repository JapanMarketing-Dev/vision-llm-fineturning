#!/usr/bin/env python3
"""
VRD-IU Track B - Evaluation Script (Qwen3-VL)
==============================================
Qwen3-VL-7B-Instructを使用した評価スクリプト。
"""

import os
import json
import re
import ast
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# デフォルトモデル（Qwen3-VL-8Bを使用）
DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"


@dataclass
class BBox:
    """バウンディングボックス"""
    x: float
    y: float
    width: float
    height: float
    confidence: float = 1.0
    
    def to_xywh(self) -> List[float]:
        return [self.x, self.y, self.width, self.height]
    
    @classmethod
    def from_normalized(cls, bbox: List[float], img_width: int, img_height: int) -> "BBox":
        """正規化座標（0-1000）から実座標に変換"""
        x1, y1, x2, y2 = bbox
        x = (x1 / 1000) * img_width
        y = (y1 / 1000) * img_height
        w = ((x2 - x1) / 1000) * img_width
        h = ((y2 - y1) / 1000) * img_height
        return cls(x=x, y=y, width=w, height=h)


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """IoUを計算（両方とも[x, y, width, height]形式）"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # 交差領域
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height
    
    # 各ボックスの面積
    area1 = w1 * h1
    area2 = w2 * h2
    
    # IoU
    union_area = area1 + area2 - inter_area
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def calculate_map(predictions: List[Dict], ground_truths: List[Dict], iou_threshold: float = 0.5) -> Dict:
    """Mean Average Precision を計算"""
    if not predictions or not ground_truths:
        return {"map": 0.0, "precision": 0.0, "recall": 0.0}
    
    # マッチング
    tp = 0
    total_pred = len(predictions)
    total_gt = len(ground_truths)
    
    # 予測と正解をマッチング
    gt_dict = {(gt["file"], gt["key_query"]): gt["bbox"] for gt in ground_truths}
    
    ious = []
    for pred in predictions:
        key = (pred["file"], pred["key_query"])
        if key in gt_dict:
            gt_bbox = gt_dict[key]
            pred_bbox = pred["bbox"]
            iou = calculate_iou(pred_bbox, gt_bbox)
            ious.append(iou)
            if iou >= iou_threshold:
                tp += 1
        else:
            ious.append(0.0)
    
    precision = tp / total_pred if total_pred > 0 else 0
    recall = tp / total_gt if total_gt > 0 else 0
    
    # 平均IoU
    avg_iou = np.mean(ious) if ious else 0.0
    
    return {
        "map": precision,  # 簡易MAP（precision@0.5）
        "precision": precision,
        "recall": recall,
        "avg_iou": avg_iou,
        "tp": tp,
        "total_pred": total_pred,
        "total_gt": total_gt,
    }


class Qwen3VLEvaluator:
    """Qwen3-VL評価クラス"""
    
    def __init__(self, model_name: str = DEFAULT_MODEL, use_4bit: bool = True):
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.model = None
        self.processor = None
        
    def load(self, lora_path: str = None):
        """モデルをロード"""
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from peft import PeftModel
        
        print(f"📥 モデルをロード: {self.model_name}")
        
        hf_token = os.environ.get("HF_TOKEN")
        
        # プロセッサをロード
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            token=hf_token,
            trust_remote_code=True,
        )
        
        # モデルをロード（AutoModelForImageTextToTextを使用 - Qwen3-VL用）
        if self.use_4bit and torch.cuda.is_available():
            print("✅ 4bit量子化を使用")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                token=hf_token,
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                token=hf_token,
                trust_remote_code=True,
            )
        
        # LoRAアダプターをロード
        if lora_path and os.path.exists(lora_path):
            print(f"📥 LoRAアダプターをロード: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
        
        self.model.eval()
        print("✅ モデルロード完了")
    
    def predict(self, image_path: str, key_query: str, debug: bool = False) -> Optional[BBox]:
        """バウンディングボックスを予測"""
        try:
            image = Image.open(image_path).convert("RGB")
            img_width, img_height = image.size
            
            # プロンプト（Qwen3-VL用に調整）
            prompt = (
                f"このドキュメント画像から「{key_query}」に対応する値の位置を特定してください。"
                "バウンディングボックスを[x1, y1, x2, y2]形式で出力してください。"
                "座標は0-1000の正規化座標です。"
            )
            
            # メッセージ形式
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            
            # テンプレート適用
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            # 入力処理
            inputs = self.processor(
                text=[text],
                images=[image],
                return_tensors="pt",
                padding=True,
            )
            
            if torch.cuda.is_available():
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # 生成
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                )
            
            # デコード
            generated_text = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            # バウンディングボックスを抽出
            bbox = self._parse_bbox(generated_text, img_width, img_height, debug=debug)
            return bbox
            
        except Exception as e:
            print(f"Error: {e}")
            return None
    
    def _parse_bbox(self, text: str, img_width: int, img_height: int, debug: bool = False) -> Optional[BBox]:
        """テキストからバウンディングボックスを抽出"""
        # assistantの回答部分だけを抽出
        if "assistant" in text.lower():
            parts = text.lower().split("assistant")
            text = parts[-1]  # 最後のassistant以降を使用
        
        if debug:
            print(f"  [DEBUG] Parsed text: {text[:200]}")
        
        try:
            # Qwen3-VL形式: [x1, y1, x2, y2] 配列（最優先）
            array_match = re.search(r'\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]', text)
            if array_match:
                values = [float(x) for x in array_match.groups()]
                if debug:
                    print(f"  [DEBUG] Found array: {values}")
                return BBox.from_normalized(values, img_width, img_height)
            
            # bbox_2d形式を探す（Qwen2.5-VLの出力形式）
            bbox_2d_match = re.search(r'"bbox_2d"\s*:\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', text)
            if bbox_2d_match:
                values = [float(x) for x in bbox_2d_match.groups()]
                return BBox.from_normalized(values, img_width, img_height)
            
            # <box>形式
            box_match = re.search(r'<box>\s*\(?(\d+)[,\s]+(\d+)\)?\s*[,\s]*\(?(\d+)[,\s]+(\d+)\)?', text)
            if box_match:
                values = [float(x) for x in box_match.groups()]
                return BBox.from_normalized(values, img_width, img_height)
            
            # 括弧形式: (x1, y1), (x2, y2)
            paren_match = re.search(r'\((\d+)[,\s]+(\d+)\)[,\s]+\((\d+)[,\s]+(\d+)\)', text)
            if paren_match:
                values = [float(x) for x in paren_match.groups()]
                return BBox.from_normalized(values, img_width, img_height)
            
            # JSONを探す（エラーは無視）
            try:
                json_match = re.search(r'\{[^}]+\}', text)
                if json_match:
                    data = json.loads(json_match.group())
                    if "bbox_2d" in data:
                        bbox_values = data["bbox_2d"]
                        if len(bbox_values) == 4:
                            return BBox.from_normalized(bbox_values, img_width, img_height)
                    if "bbox" in data:
                        bbox_values = data["bbox"]
                        if len(bbox_values) == 4:
                            return BBox.from_normalized(bbox_values, img_width, img_height)
            except json.JSONDecodeError:
                pass  # JSONパースエラーは無視
            
            # スペース区切り4数値
            nums_match = re.search(r'(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', text)
            if nums_match:
                values = [float(x) for x in nums_match.groups()]
                return BBox.from_normalized(values, img_width, img_height)
            
        except Exception as e:
            print(f"Parse error: {e}")
        
        return None


def evaluate_on_validation(
    val_csv_path: str,
    image_dir: str,
    model_name: str = DEFAULT_MODEL,
    num_samples: int = 50,
    iou_threshold: float = 0.5,
    debug: bool = False,
    lora_path: str = None,
):
    """バリデーションデータで評価"""
    print("=" * 60)
    print("🔮 VRD-IU Track B - Validation Evaluation (Qwen3-VL)")
    print("=" * 60)
    
    # バリデーションデータをロード
    val_df = pd.read_csv(val_csv_path)
    print(f"📥 バリデーションデータ: {len(val_df)} サンプル")
    
    # サンプル数を制限
    if num_samples > 0 and num_samples < len(val_df):
        val_df = val_df.head(num_samples)
        print(f"📌 {num_samples} サンプルに制限")
    
    # モデルをロード
    evaluator = Qwen3VLEvaluator(model_name=model_name)
    evaluator.load(lora_path=lora_path)
    
    # 予測
    predictions = []
    ground_truths = []
    
    for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="評価中"):
        file_name = row["file"]
        key_query = row["key_fix_text"]
        gt_bbox = ast.literal_eval(row["label(bbox)"])
        
        # 画像パス
        image_path = os.path.join(image_dir, "val_images", file_name)
        if not os.path.exists(image_path):
            continue
        
        # 正解データ
        ground_truths.append({
            "file": file_name,
            "key_query": key_query,
            "bbox": gt_bbox,  # [x, y, width, height]
        })
        
        # 予測（debugがTrueならraw outputを表示）
        bbox = evaluator.predict(image_path, key_query, debug=debug)
        
        if bbox:
            pred_bbox = bbox.to_xywh()
            predictions.append({
                "file": file_name,
                "key_query": key_query,
                "bbox": pred_bbox,
                "confidence": bbox.confidence,
            })
            if debug:
                iou = calculate_iou(pred_bbox, gt_bbox)
                print(f"  Pred: {[round(x,1) for x in pred_bbox]}, GT: {gt_bbox}, IoU: {iou:.3f}")
        else:
            # デフォルト予測
            predictions.append({
                "file": file_name,
                "key_query": key_query,
                "bbox": [0, 0, 10, 10],
                "confidence": 0.0,
            })
            if debug:
                print(f"  Failed to predict")
    
    # 評価
    metrics = calculate_map(predictions, ground_truths, iou_threshold=iou_threshold)
    
    print("\n" + "=" * 60)
    print("📊 評価結果")
    print("=" * 60)
    print(f"サンプル数: {len(predictions)}")
    print(f"MAP@0.5: {metrics['map']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"Average IoU: {metrics['avg_iou']:.4f}")
    print(f"True Positives: {metrics['tp']} / {metrics['total_gt']}")
    
    return metrics, predictions, ground_truths


def main():
    parser = argparse.ArgumentParser(description="VRD-IU Track B Evaluation (Qwen3-VL)")
    parser.add_argument("--val-csv", type=str, default="data/val_dataframe.csv")
    parser.add_argument("--image-dir", type=str, default="data")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--num-samples", type=int, default=50, help="評価サンプル数（0=全て）")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="IoU閾値")
    parser.add_argument("--debug", action="store_true", help="デバッグ出力")
    parser.add_argument("--lora-path", type=str, default=None, help="LoRAアダプターパス")
    args = parser.parse_args()
    
    metrics, predictions, ground_truths = evaluate_on_validation(
        val_csv_path=args.val_csv,
        image_dir=args.image_dir,
        model_name=args.model,
        num_samples=args.num_samples,
        iou_threshold=args.iou_threshold,
        debug=args.debug,
        lora_path=args.lora_path,
    )


if __name__ == "__main__":
    main()
