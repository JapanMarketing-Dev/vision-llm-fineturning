#!/usr/bin/env python3
"""
DeepSeek-OCR Evaluation for VRD-IU Track B
Key Information Localization Task

Zero-shot evaluation using DeepSeek-OCR's grounding capability
"""

import os
import re
import ast
import argparse
from typing import Optional, List, Tuple
from dataclasses import dataclass
import torch
from PIL import Image
import pandas as pd
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# Constants
DEFAULT_MODEL = "unsloth/DeepSeek-OCR"


@dataclass
class BBox:
    """Bounding box class"""
    x: float
    y: float
    width: float
    height: float
    confidence: float = 1.0
    
    @classmethod
    def from_normalized(cls, coords: List[float], img_width: int, img_height: int, scale: int = 1000):
        """Create from normalized [x1, y1, x2, y2] coordinates"""
        x1, y1, x2, y2 = coords
        x = x1 / scale * img_width
        y = y1 / scale * img_height
        w = (x2 - x1) / scale * img_width
        h = (y2 - y1) / scale * img_height
        return cls(x=x, y=y, width=w, height=h)
    
    def to_xywh(self) -> List[float]:
        """Convert to [x, y, width, height] format"""
        return [self.x, self.y, self.width, self.height]


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """Calculate IoU between two boxes in [x, y, w, h] format"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to [x1, y1, x2, y2]
    box1_x1, box1_y1 = x1, y1
    box1_x2, box1_y2 = x1 + w1, y1 + h1
    box2_x1, box2_y1 = x2, y2
    box2_x2, box2_y2 = x2 + w2, y2 + h2
    
    # Intersection
    inter_x1 = max(box1_x1, box2_x1)
    inter_y1 = max(box1_y1, box2_y1)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    if union_area <= 0:
        return 0.0
    
    return inter_area / union_area


class DeepSeekOCREvaluator:
    """DeepSeek-OCR evaluator for grounding task"""
    
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load(self):
        """Load model and tokenizer"""
        print(f"📥 モデルをロード: {self.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        self.model = AutoModel.from_pretrained(
            self.model_name,
            _attn_implementation='flash_attention_2',
            trust_remote_code=True,
            use_safetensors=True,
        )
        self.model = self.model.eval().cuda().to(torch.bfloat16)
        print("✅ モデルロード完了")
    
    def predict(self, image_path: str, key_query: str, debug: bool = False) -> Optional[BBox]:
        """Predict bounding box for key query"""
        try:
            with Image.open(image_path) as img:
                img_width, img_height = img.size
            
            # Use grounding prompt
            prompt = f"<image>\n<|grounding|>Find the bounding box for '{key_query}'. Output: [x1, y1, x2, y2]"
            
            # Use model's infer method
            result = self.model.infer(
                self.tokenizer,
                prompt=prompt,
                image_file=image_path,
                base_size=1024,
                image_size=640,
                crop_mode=True,
                save_results=False,
                test_compress=False
            )
            
            if debug:
                print(f"  [DEBUG] Raw output: {result[:200] if result else 'None'}")
            
            # Parse bbox from result
            bbox = self._parse_bbox(result, img_width, img_height, debug)
            return bbox
            
        except Exception as e:
            print(f"Error: {e}")
            return None
    
    def _parse_bbox(self, text: str, img_width: int, img_height: int, debug: bool = False) -> Optional[BBox]:
        """Parse bounding box from model output"""
        if not text:
            return None
        
        try:
            # Look for [x1, y1, x2, y2] pattern
            array_match = re.search(r'\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]', text)
            if array_match:
                values = [float(x) for x in array_match.groups()]
                if debug:
                    print(f"  [DEBUG] Found array: {values}")
                return BBox.from_normalized(values, img_width, img_height)
            
            # Look for box tags: <box>x1 y1 x2 y2</box>
            box_match = re.search(r'<box>\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*</box>', text)
            if box_match:
                values = [float(x) for x in box_match.groups()]
                return BBox.from_normalized(values, img_width, img_height)
            
            # Look for coordinate pairs: (x1,y1), (x2,y2)
            coord_match = re.search(r'\((\d+),\s*(\d+)\)[,\s]*\((\d+),\s*(\d+)\)', text)
            if coord_match:
                values = [float(x) for x in coord_match.groups()]
                return BBox.from_normalized(values, img_width, img_height)
            
        except Exception as e:
            print(f"Parse error: {e}")
        
        return None


def evaluate_on_validation(
    val_csv: str,
    image_dir: str,
    model_name: str = DEFAULT_MODEL,
    num_samples: Optional[int] = None,
    debug: bool = False
):
    """Run evaluation on validation set"""
    print("=" * 60)
    print("🔮 VRD-IU Track B - Validation Evaluation (DeepSeek-OCR)")
    print("=" * 60)
    
    # Load validation data
    val_df = pd.read_csv(val_csv)
    print(f"📥 バリデーションデータ: {len(val_df)} サンプル")
    
    if num_samples:
        val_df = val_df.head(num_samples)
        print(f"📌 {num_samples} サンプルに制限")
    
    # Load evaluator
    evaluator = DeepSeekOCREvaluator(model_name=model_name)
    evaluator.load()
    
    # Predictions
    predictions = []
    ground_truths = []
    
    for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="評価中"):
        file_name = row["file"]
        key_query = row["key_fix_text"]
        gt_bbox = ast.literal_eval(row["label(bbox)"])
        
        # Image path
        image_path = os.path.join(image_dir, "val_images", file_name)
        if not os.path.exists(image_path):
            continue
        
        # Ground truth
        ground_truths.append({
            "file": file_name,
            "key_query": key_query,
            "bbox": gt_bbox,
        })
        
        # Predict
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
            # Default prediction
            predictions.append({
                "file": file_name,
                "key_query": key_query,
                "bbox": [0, 0, 10, 10],
                "confidence": 0.0,
            })
            if debug:
                print(f"  Failed to predict")
    
    # Calculate metrics
    true_positives = 0
    total_iou = 0.0
    
    for pred, gt in zip(predictions, ground_truths):
        iou = calculate_iou(pred["bbox"], gt["bbox"])
        total_iou += iou
        if iou >= 0.5:
            true_positives += 1
    
    n = len(predictions)
    map_50 = true_positives / n if n > 0 else 0.0
    avg_iou = total_iou / n if n > 0 else 0.0
    
    print("\n" + "=" * 60)
    print("📊 評価結果")
    print("=" * 60)
    print(f"サンプル数: {n}")
    print(f"MAP@0.5: {map_50:.4f}")
    print(f"Precision: {map_50:.4f}")
    print(f"Recall: {map_50:.4f}")
    print(f"Average IoU: {avg_iou:.4f}")
    print(f"True Positives: {true_positives} / {n}")
    
    return {
        "map_50": map_50,
        "precision": map_50,
        "recall": map_50,
        "avg_iou": avg_iou,
        "true_positives": true_positives,
        "total": n,
    }


def main():
    parser = argparse.ArgumentParser(description="DeepSeek-OCR Evaluation")
    parser.add_argument("--val-csv", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    
    evaluate_on_validation(
        val_csv=args.val_csv,
        image_dir=args.image_dir,
        model_name=args.model_name,
        num_samples=args.num_samples,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
