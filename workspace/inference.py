#!/usr/bin/env python3
"""
VRD-IU Track B - Inference Script
==================================
Qwen3-VL + Grounding DINO ハイブリッド推論スクリプト。
テストデータに対してバウンディングボックスを予測し、
MAP評価と提出ファイル生成を行う。
"""

import os
import json
import re
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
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
    
    def to_xyxy(self) -> List[float]:
        """[x1, y1, x2, y2]形式に変換"""
        return [self.x, self.y, self.x + self.width, self.y + self.height]
    
    def to_xywh(self) -> List[float]:
        """[x, y, width, height]形式に変換"""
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


class Qwen3VLInference:
    """Qwen3-VL推論クラス"""
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        lora_path: Optional[str] = None,
        device: str = "cuda",
        use_4bit: bool = True,
    ):
        self.model_name = model_name
        self.lora_path = lora_path
        self.device = device
        self.use_4bit = use_4bit
        self.model = None
        self.processor = None
        
    def load(self):
        """モデルをロード"""
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
        from peft import PeftModel
        
        print(f"📥 モデルをロード: {self.model_name}")
        
        hf_token = os.environ.get("HF_TOKEN")
        
        # プロセッサをロード
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            token=hf_token,
            trust_remote_code=True,
        )
        
        # モデルをロード
        if self.use_4bit and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                token=hf_token,
                trust_remote_code=True,
            )
        else:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                token=hf_token,
                trust_remote_code=True,
            )
        
        # LoRAアダプターをロード
        if self.lora_path and os.path.exists(self.lora_path):
            print(f"📥 LoRAアダプターをロード: {self.lora_path}")
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)
        
        self.model.eval()
        print("✅ モデルロード完了")
    
    def predict(self, image_path: str, key_query: str) -> Optional[BBox]:
        """画像とクエリからバウンディングボックスを予測"""
        try:
            image = Image.open(image_path).convert("RGB")
            img_width, img_height = image.size
            
            # プロンプト構築
            prompt = (
                f"このドキュメント画像から「{key_query}」に対応する値が記載されている領域の"
                "バウンディングボックスを出力してください。"
                "出力形式: {\"bbox\": [x1, y1, x2, y2], \"label\": \"キー名\"}"
            )
            
            # 入力を準備
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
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
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
            
            # デコード
            generated_text = self.processor.decode(outputs[0], skip_special_tokens=True)
            
            # JSONを抽出
            bbox = self._parse_bbox_from_text(generated_text, img_width, img_height)
            return bbox
            
        except Exception as e:
            print(f"Warning: Prediction failed for {image_path}: {e}")
            return None
    
    def _parse_bbox_from_text(self, text: str, img_width: int, img_height: int) -> Optional[BBox]:
        """テキストからバウンディングボックスを抽出"""
        try:
            # JSONを探す
            json_match = re.search(r'\{[^}]+\}', text)
            if json_match:
                data = json.loads(json_match.group())
                if "bbox" in data:
                    bbox_values = data["bbox"]
                    if len(bbox_values) == 4:
                        # 正規化座標（0-1000）から実座標に変換
                        return BBox.from_normalized(bbox_values, img_width, img_height)
            
            # 配列形式を探す
            array_match = re.search(r'\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]', text)
            if array_match:
                values = [float(x) for x in array_match.groups()]
                return BBox.from_normalized(values, img_width, img_height)
            
        except Exception as e:
            pass
        
        return None


class GroundingDINOInference:
    """Grounding DINO推論クラス"""
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = None
        self.processor = None
    
    def load(self):
        """モデルをロード"""
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            
            print("📥 Grounding DINOをロード...")
            
            model_id = "IDEA-Research/grounding-dino-base"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
            
            if torch.cuda.is_available():
                self.model = self.model.to(self.device)
            
            self.model.eval()
            print("✅ Grounding DINOロード完了")
            
        except Exception as e:
            print(f"⚠️ Grounding DINOのロードに失敗: {e}")
            self.model = None
    
    def predict(self, image_path: str, key_query: str, threshold: float = 0.3) -> Optional[BBox]:
        """画像とクエリからバウンディングボックスを予測"""
        if self.model is None:
            return None
        
        try:
            image = Image.open(image_path).convert("RGB")
            
            inputs = self.processor(images=image, text=key_query, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=threshold,
                text_threshold=threshold,
                target_sizes=[image.size[::-1]],
            )[0]
            
            if len(results["boxes"]) > 0:
                # 最も信頼度の高いボックスを選択
                idx = results["scores"].argmax().item()
                box = results["boxes"][idx].cpu().numpy()
                score = results["scores"][idx].item()
                
                # [x1, y1, x2, y2] -> BBox
                return BBox(
                    x=box[0],
                    y=box[1],
                    width=box[2] - box[0],
                    height=box[3] - box[1],
                    confidence=score,
                )
            
        except Exception as e:
            pass
        
        return None


class HybridInference:
    """Qwen3-VL + Grounding DINO ハイブリッド推論"""
    
    def __init__(
        self,
        qwen_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        lora_path: Optional[str] = None,
        use_grounding_dino: bool = True,
        qwen_weight: float = 0.6,
        gdino_weight: float = 0.4,
    ):
        self.qwen = Qwen3VLInference(model_name=qwen_model, lora_path=lora_path)
        self.gdino = GroundingDINOInference() if use_grounding_dino else None
        self.qwen_weight = qwen_weight
        self.gdino_weight = gdino_weight
    
    def load(self):
        """モデルをロード"""
        self.qwen.load()
        if self.gdino:
            self.gdino.load()
    
    def predict(self, image_path: str, key_query: str) -> Optional[BBox]:
        """ハイブリッド推論"""
        qwen_bbox = self.qwen.predict(image_path, key_query)
        
        if self.gdino and self.gdino.model is not None:
            gdino_bbox = self.gdino.predict(image_path, key_query)
            
            # 両方の結果がある場合、重み付け平均
            if qwen_bbox and gdino_bbox:
                return self._weighted_box_fusion(qwen_bbox, gdino_bbox)
            elif gdino_bbox:
                return gdino_bbox
        
        return qwen_bbox
    
    def _weighted_box_fusion(self, bbox1: BBox, bbox2: BBox) -> BBox:
        """重み付けボックス統合"""
        w1, w2 = self.qwen_weight, self.gdino_weight
        total_weight = w1 + w2
        
        return BBox(
            x=(bbox1.x * w1 + bbox2.x * w2) / total_weight,
            y=(bbox1.y * w1 + bbox2.y * w2) / total_weight,
            width=(bbox1.width * w1 + bbox2.width * w2) / total_weight,
            height=(bbox1.height * w1 + bbox2.height * w2) / total_weight,
            confidence=(bbox1.confidence * w1 + bbox2.confidence * w2) / total_weight,
        )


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


def calculate_map(predictions: List[Dict], ground_truths: List[Dict], iou_threshold: float = 0.5) -> float:
    """Mean Average Precision を計算"""
    if not predictions or not ground_truths:
        return 0.0
    
    # 画像ごとにグループ化
    gt_by_image = {}
    for gt in ground_truths:
        key = (gt["file"], gt["key_query"])
        gt_by_image[key] = gt["bbox"]
    
    # 予測をスコアでソート
    sorted_preds = sorted(predictions, key=lambda x: x.get("confidence", 1.0), reverse=True)
    
    tp = 0
    fp = 0
    total_gt = len(ground_truths)
    
    precisions = []
    recalls = []
    
    matched_gt = set()
    
    for pred in sorted_preds:
        key = (pred["file"], pred["key_query"])
        
        if key in gt_by_image and key not in matched_gt:
            gt_bbox = gt_by_image[key]
            pred_bbox = pred["bbox"]
            
            iou = calculate_iou(pred_bbox, gt_bbox)
            
            if iou >= iou_threshold:
                tp += 1
                matched_gt.add(key)
            else:
                fp += 1
        else:
            fp += 1
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / total_gt if total_gt > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)
    
    # AP計算（11点補間）
    ap = 0
    for t in np.linspace(0, 1, 11):
        prec_at_recall = [p for p, r in zip(precisions, recalls) if r >= t]
        if prec_at_recall:
            ap += max(prec_at_recall) / 11
    
    return ap


def run_inference(
    test_data_path: str,
    image_dir: str,
    output_path: str,
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    lora_path: Optional[str] = None,
    use_grounding_dino: bool = True,
):
    """推論を実行"""
    print("=" * 60)
    print("🔮 VRD-IU Track B - Inference")
    print("=" * 60)
    
    # テストデータをロード
    test_samples = []
    with open(test_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            test_samples.append(json.loads(line))
    
    print(f"📥 テストサンプル数: {len(test_samples)}")
    
    # モデルをロード
    inference = HybridInference(
        qwen_model=model_name,
        lora_path=lora_path,
        use_grounding_dino=use_grounding_dino,
    )
    inference.load()
    
    # 推論実行
    predictions = []
    
    for sample in tqdm(test_samples, desc="推論中"):
        image_path = sample.get("image", "")
        
        # 画像パスの解決
        if not os.path.exists(image_path):
            # ファイル名から探す
            filename = os.path.basename(image_path)
            for subdir in ["test_images", "handwritten_images"]:
                test_path = os.path.join(image_dir, subdir, filename)
                if os.path.exists(test_path):
                    image_path = test_path
                    break
        
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            predictions.append({
                "id": sample.get("id"),
                "file": sample.get("image"),
                "key_query": sample.get("key_query"),
                "bbox": [0, 0, 10, 10],  # デフォルト
                "confidence": 0.0,
            })
            continue
        
        # 推論
        bbox = inference.predict(image_path, sample.get("key_query", ""))
        
        if bbox:
            predictions.append({
                "id": sample.get("id"),
                "file": sample.get("image"),
                "key_query": sample.get("key_query"),
                "bbox": bbox.to_xywh(),
                "confidence": bbox.confidence,
            })
        else:
            predictions.append({
                "id": sample.get("id"),
                "file": sample.get("image"),
                "key_query": sample.get("key_query"),
                "bbox": [0, 0, 10, 10],  # デフォルト
                "confidence": 0.0,
            })
    
    # 結果を保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ 予測結果を保存: {output_path}")
    print(f"   予測数: {len(predictions)}")
    
    return predictions


def main():
    """メイン処理"""
    parser = argparse.ArgumentParser(description="VRD-IU Track B Inference")
    parser.add_argument("--test-data", type=str, default="/data/processed/test.jsonl", help="テストデータパス")
    parser.add_argument("--image-dir", type=str, default="/data", help="画像ディレクトリ")
    parser.add_argument("--output", type=str, default="/outputs/predictions.json", help="出力パス")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="モデル名")
    parser.add_argument("--lora-path", type=str, default=None, help="LoRAアダプターパス")
    parser.add_argument("--no-grounding-dino", action="store_true", help="Grounding DINOを無効化")
    parser.add_argument("--serve", action="store_true", help="APIサーバーとして起動")
    parser.add_argument("--port", type=int, default=8000, help="APIサーバーポート")
    args = parser.parse_args()
    
    if args.serve:
        # APIサーバーモード
        run_api_server(args)
    else:
        # バッチ推論モード
        run_inference(
            test_data_path=args.test_data,
            image_dir=args.image_dir,
            output_path=args.output,
            model_name=args.model,
            lora_path=args.lora_path,
            use_grounding_dino=not args.no_grounding_dino,
        )


def run_api_server(args):
    """APIサーバーを起動"""
    from fastapi import FastAPI, UploadFile, File, Form
    from fastapi.responses import JSONResponse
    import uvicorn
    import tempfile
    
    app = FastAPI(title="VRD-IU Track B API")
    
    # グローバル推論インスタンス
    inference = None
    
    @app.on_event("startup")
    async def startup():
        global inference
        inference = HybridInference(
            qwen_model=args.model,
            lora_path=args.lora_path,
            use_grounding_dino=not args.no_grounding_dino,
        )
        inference.load()
    
    @app.post("/predict")
    async def predict(
        image: UploadFile = File(...),
        key_query: str = Form(...),
    ):
        # 一時ファイルに保存
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            content = await image.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        try:
            bbox = inference.predict(tmp_path, key_query)
            
            if bbox:
                return JSONResponse({
                    "success": True,
                    "bbox": bbox.to_xywh(),
                    "confidence": bbox.confidence,
                })
            else:
                return JSONResponse({
                    "success": False,
                    "error": "No bounding box detected",
                })
        finally:
            os.unlink(tmp_path)
    
    @app.get("/health")
    async def health():
        return {"status": "ok"}
    
    print(f"🚀 APIサーバーを起動: http://0.0.0.0:{args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
