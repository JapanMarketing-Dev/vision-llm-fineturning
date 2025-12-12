#!/usr/bin/env python3
"""
VRD-IU Track B - Florence-2 + Grounding DINO Evaluation
========================================================
Florence-2とGrounding DINOのアンサンブル評価。
"""

import os
import re
import ast
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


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
    
    def to_xyxy(self) -> List[float]:
        return [self.x, self.y, self.x + self.width, self.y + self.height]


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """IoUを計算（両方とも[x, y, width, height]形式）"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height
    
    area1 = w1 * h1
    area2 = w2 * h2
    
    union_area = area1 + area2 - inter_area
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


class Florence2Inference:
    """Florence-2推論クラス"""
    
    def __init__(self, model_name: str = "microsoft/Florence-2-base", lora_path: str = None):
        self.model_name = model_name
        self.lora_path = lora_path
        self.model = None
        self.processor = None
    
    def load(self):
        from transformers import AutoModelForCausalLM, AutoProcessor
        from peft import PeftModel
        
        print(f"📥 Florence-2をロード: {self.model_name}")
        
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",
        )
        
        if self.lora_path and os.path.exists(self.lora_path):
            print(f"📥 LoRAアダプターをロード: {self.lora_path}")
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)
        
        self.model.eval()
        print("✅ Florence-2ロード完了")
    
    def predict(self, image_path: str, key_query: str) -> Optional[BBox]:
        """バウンディングボックスを予測"""
        try:
            image = Image.open(image_path).convert("RGB")
            img_width, img_height = image.size
            
            # Florence-2形式のプロンプト
            prompt = f"<CAPTION_TO_PHRASE_GROUNDING>{key_query}"
            
            inputs = self.processor(
                text=prompt,
                images=image,
                return_tensors="pt",
            ).to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                )
            
            generated = self.processor.decode(outputs[0], skip_special_tokens=False)
            
            # bboxを抽出
            bbox = self._parse_bbox(generated, img_width, img_height)
            return bbox
            
        except Exception as e:
            print(f"Florence-2 Error: {e}")
            return None
    
    def _parse_bbox(self, text: str, img_width: int, img_height: int) -> Optional[BBox]:
        """Florence-2出力からbboxを抽出"""
        try:
            # <loc_XXX>形式を探す
            loc_pattern = r'<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>'
            match = re.search(loc_pattern, text)
            
            if match:
                x1, y1, x2, y2 = [int(x) for x in match.groups()]
                # 0-1000正規化座標から実座標に変換
                x = (x1 / 1000) * img_width
                y = (y1 / 1000) * img_height
                w = ((x2 - x1) / 1000) * img_width
                h = ((y2 - y1) / 1000) * img_height
                return BBox(x=x, y=y, width=w, height=h)
            
            # bbox形式を探す（フォールバック）
            bbox_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]'
            match = re.search(bbox_pattern, text)
            if match:
                x1, y1, x2, y2 = [int(x) for x in match.groups()]
                x = (x1 / 1000) * img_width
                y = (y1 / 1000) * img_height
                w = ((x2 - x1) / 1000) * img_width
                h = ((y2 - y1) / 1000) * img_height
                return BBox(x=x, y=y, width=w, height=h)
                
        except Exception as e:
            pass
        
        return None


class GroundingDINOInference:
    """Grounding DINO推論クラス"""
    
    def __init__(self):
        self.model = None
        self.processor = None
    
    def load(self):
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            
            print("📥 Grounding DINOをロード...")
            
            model_id = "IDEA-Research/grounding-dino-tiny"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
            
            if torch.cuda.is_available():
                self.model = self.model.to("cuda")
            
            self.model.eval()
            print("✅ Grounding DINOロード完了")
            return True
        except Exception as e:
            print(f"⚠️ Grounding DINOロード失敗: {e}")
            return False
    
    def predict(self, image_path: str, key_query: str, threshold: float = 0.2) -> Optional[BBox]:
        """バウンディングボックスを予測"""
        if self.model is None:
            return None
            
        try:
            image = Image.open(image_path).convert("RGB")
            img_width, img_height = image.size
            
            # テキストプロンプト
            text = f"{key_query}."
            
            inputs = self.processor(images=image, text=text, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=threshold,
                text_threshold=threshold,
                target_sizes=[(img_height, img_width)],
            )[0]
            
            if len(results["boxes"]) > 0:
                # 最も信頼度の高いボックスを選択
                best_idx = results["scores"].argmax().item()
                box = results["boxes"][best_idx].cpu().numpy()
                score = results["scores"][best_idx].item()
                
                x1, y1, x2, y2 = box
                return BBox(
                    x=float(x1),
                    y=float(y1),
                    width=float(x2 - x1),
                    height=float(y2 - y1),
                    confidence=score,
                )
            
        except Exception as e:
            pass
        
        return None


def weighted_box_fusion(boxes: List[BBox], weights: List[float] = None) -> Optional[BBox]:
    """複数のbboxを重み付き融合"""
    valid_boxes = [b for b in boxes if b is not None]
    if not valid_boxes:
        return None
    
    if len(valid_boxes) == 1:
        return valid_boxes[0]
    
    if weights is None:
        weights = [b.confidence for b in valid_boxes]
    
    total_weight = sum(weights)
    if total_weight == 0:
        weights = [1.0] * len(valid_boxes)
        total_weight = len(valid_boxes)
    
    x = sum(b.x * w for b, w in zip(valid_boxes, weights)) / total_weight
    y = sum(b.y * w for b, w in zip(valid_boxes, weights)) / total_weight
    width = sum(b.width * w for b, w in zip(valid_boxes, weights)) / total_weight
    height = sum(b.height * w for b, w in zip(valid_boxes, weights)) / total_weight
    
    return BBox(x=x, y=y, width=width, height=height)


def evaluate(
    val_csv_path: str,
    image_dir: str,
    florence_lora_path: str = None,
    num_samples: int = 100,
    use_grounding_dino: bool = True,
    iou_threshold: float = 0.5,
    debug: bool = False,
):
    """評価を実行"""
    print("=" * 60)
    print("🔮 VRD-IU Track B - Florence-2 + Grounding DINO Evaluation")
    print("=" * 60)
    
    # バリデーションデータをロード
    val_df = pd.read_csv(val_csv_path)
    print(f"📥 バリデーションデータ: {len(val_df)} サンプル")
    
    if num_samples > 0 and num_samples < len(val_df):
        val_df = val_df.head(num_samples)
        print(f"📌 {num_samples} サンプルに制限")
    
    # モデルをロード
    florence = Florence2Inference(lora_path=florence_lora_path)
    florence.load()
    
    grounding_dino = None
    if use_grounding_dino:
        grounding_dino = GroundingDINOInference()
        if not grounding_dino.load():
            grounding_dino = None
    
    # 予測
    predictions = []
    ground_truths = []
    
    for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="評価中"):
        file_name = row["file"]
        key_query = row["key_fix_text"]
        gt_bbox = ast.literal_eval(row["label(bbox)"])
        
        image_path = os.path.join(image_dir, "val_images", file_name)
        if not os.path.exists(image_path):
            continue
        
        ground_truths.append({
            "file": file_name,
            "key_query": key_query,
            "bbox": gt_bbox,
        })
        
        # Florence-2予測
        florence_bbox = florence.predict(image_path, key_query)
        
        # Grounding DINO予測
        dino_bbox = None
        if grounding_dino:
            dino_bbox = grounding_dino.predict(image_path, key_query)
        
        # アンサンブル
        if use_grounding_dino and dino_bbox:
            # 両方の予測を融合
            final_bbox = weighted_box_fusion(
                [florence_bbox, dino_bbox],
                weights=[0.6, 0.4],  # Florence-2を優先
            )
        else:
            final_bbox = florence_bbox
        
        if final_bbox:
            pred_bbox = final_bbox.to_xywh()
            predictions.append({
                "file": file_name,
                "key_query": key_query,
                "bbox": pred_bbox,
            })
            if debug:
                iou = calculate_iou(pred_bbox, gt_bbox)
                print(f"  Pred: {[round(x,1) for x in pred_bbox]}, GT: {gt_bbox}, IoU: {iou:.3f}")
        else:
            predictions.append({
                "file": file_name,
                "key_query": key_query,
                "bbox": [0, 0, 10, 10],
            })
            if debug:
                print(f"  Failed to predict")
    
    # 評価
    tp = 0
    ious = []
    for pred, gt in zip(predictions, ground_truths):
        iou = calculate_iou(pred["bbox"], gt["bbox"])
        ious.append(iou)
        if iou >= iou_threshold:
            tp += 1
    
    total = len(predictions)
    map_score = tp / total if total > 0 else 0
    avg_iou = np.mean(ious) if ious else 0
    
    print("\n" + "=" * 60)
    print("📊 評価結果")
    print("=" * 60)
    print(f"サンプル数: {total}")
    print(f"MAP@{iou_threshold}: {map_score:.4f}")
    print(f"Average IoU: {avg_iou:.4f}")
    print(f"True Positives: {tp} / {total}")
    
    return {"map": map_score, "avg_iou": avg_iou, "tp": tp, "total": total}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-csv", default="data/val_dataframe.csv")
    parser.add_argument("--image-dir", default="data")
    parser.add_argument("--florence-lora", default=None, help="Florence-2 LoRAパス")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--no-grounding-dino", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    
    evaluate(
        val_csv_path=args.val_csv,
        image_dir=args.image_dir,
        florence_lora_path=args.florence_lora,
        num_samples=args.num_samples,
        use_grounding_dino=not args.no_grounding_dino,
        iou_threshold=args.iou_threshold,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
