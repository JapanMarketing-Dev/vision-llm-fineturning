#!/usr/bin/env python3
"""
VRD-IU Track B - Dataset Preparation Script
============================================
Qwen3-VL ファインチューニング用にデータセットを準備するスクリプト。

データ形式:
- 入力: 画像 + キークエリ
- 出力: バウンディングボックス [x, y, width, height]
"""

import os
import json
import ast
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd
from PIL import Image
from tqdm import tqdm


class VRDIUDatasetPreparer:
    """VRD-IU Track B データセット準備クラス"""
    
    def __init__(self, data_dir: str = "/data"):
        self.data_dir = Path(data_dir)
        self.train_df: Optional[pd.DataFrame] = None
        self.val_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        
    def load_dataframes(self):
        """CSVファイルを読み込む"""
        print("📥 データフレームを読み込み中...")
        
        self.train_df = pd.read_csv(self.data_dir / "train_dataframe.csv")
        self.val_df = pd.read_csv(self.data_dir / "val_dataframe.csv")
        self.test_df = pd.read_csv(self.data_dir / "test_hand_dataframe.csv")
        
        print(f"  ✅ Train: {len(self.train_df)} samples")
        print(f"  ✅ Val: {len(self.val_df)} samples")
        print(f"  ✅ Test: {len(self.test_df)} samples")
        
    def parse_bbox(self, bbox_str: str) -> List[float]:
        """バウンディングボックス文字列をパース"""
        try:
            bbox = ast.literal_eval(bbox_str)
            return [float(x) for x in bbox]
        except:
            return [0.0, 0.0, 0.0, 0.0]
    
    def normalize_bbox(self, bbox: List[float], img_width: int, img_height: int) -> List[float]:
        """バウンディングボックスを0-1000の範囲に正規化（Qwen-VL形式）"""
        x, y, w, h = bbox
        # [x, y, width, height] -> [x1, y1, x2, y2] 正規化
        x1 = int((x / img_width) * 1000)
        y1 = int((y / img_height) * 1000)
        x2 = int(((x + w) / img_width) * 1000)
        y2 = int(((y + h) / img_height) * 1000)
        return [x1, y1, x2, y2]
    
    def get_image_path(self, filename: str, split: str = "train") -> Path:
        """画像パスを取得"""
        if split == "train":
            return self.data_dir / "train_images" / filename
        elif split == "val":
            return self.data_dir / "val_images" / filename
        elif split == "test":
            # テスト画像はtest_imagesとhandwritten_imagesの両方にある可能性
            test_path = self.data_dir / "test_images" / filename
            if test_path.exists():
                return test_path
            hand_path = self.data_dir / "handwritten_images" / filename
            if hand_path.exists():
                return hand_path
            return test_path
        return self.data_dir / "train_images" / filename
    
    def create_qwen_format_sample(
        self,
        image_path: Path,
        key_query: str,
        bbox: Optional[List[float]] = None,
        include_answer: bool = True
    ) -> Dict:
        """Qwen3-VL用のデータフォーマットを作成"""
        
        # 画像サイズを取得
        with Image.open(image_path) as img:
            img_width, img_height = img.size
        
        # システムプロンプト
        system_prompt = (
            "あなたはドキュメント画像から指定されたキー情報の位置を特定するAIアシスタントです。"
            "指定されたキークエリに対応する情報が記載されている領域のバウンディングボックスを"
            "JSON形式で出力してください。"
        )
        
        # ユーザープロンプト
        user_prompt = (
            f"このドキュメント画像から「{key_query}」に対応する値が記載されている領域の"
            "バウンディングボックスを出力してください。"
            "出力形式: {\"bbox\": [x1, y1, x2, y2], \"label\": \"キー名\"}"
        )
        
        sample = {
            "image": str(image_path),
            "image_width": img_width,
            "image_height": img_height,
            "key_query": key_query,
            "system": system_prompt,
            "user": user_prompt,
        }
        
        if include_answer and bbox is not None:
            # バウンディングボックスを正規化
            normalized_bbox = self.normalize_bbox(bbox, img_width, img_height)
            answer = json.dumps({
                "bbox": normalized_bbox,
                "label": key_query
            }, ensure_ascii=False)
            sample["assistant"] = answer
            sample["bbox_original"] = bbox
            sample["bbox_normalized"] = normalized_bbox
        
        return sample
    
    def prepare_training_data(self, output_path: Path) -> List[Dict]:
        """トレーニングデータを準備"""
        print("\n📦 トレーニングデータを準備中...")
        
        samples = []
        errors = 0
        
        for _, row in tqdm(self.train_df.iterrows(), total=len(self.train_df)):
            try:
                image_path = self.get_image_path(row['file'], split="train")
                if not image_path.exists():
                    errors += 1
                    continue
                
                bbox = self.parse_bbox(row['label(bbox)'])
                sample = self.create_qwen_format_sample(
                    image_path=image_path,
                    key_query=row['key_fix_text'],
                    bbox=bbox,
                    include_answer=True
                )
                samples.append(sample)
            except Exception as e:
                errors += 1
                continue
        
        print(f"  ✅ {len(samples)} サンプルを準備 (エラー: {errors})")
        
        # JSONLファイルに保存
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"  💾 保存: {output_path}")
        return samples
    
    def prepare_validation_data(self, output_path: Path) -> List[Dict]:
        """バリデーションデータを準備"""
        print("\n📦 バリデーションデータを準備中...")
        
        samples = []
        errors = 0
        
        for _, row in tqdm(self.val_df.iterrows(), total=len(self.val_df)):
            try:
                image_path = self.get_image_path(row['file'], split="val")
                if not image_path.exists():
                    errors += 1
                    continue
                
                bbox = self.parse_bbox(row['label(bbox)'])
                sample = self.create_qwen_format_sample(
                    image_path=image_path,
                    key_query=row['key_fix_text'],
                    bbox=bbox,
                    include_answer=True
                )
                samples.append(sample)
            except Exception as e:
                errors += 1
                continue
        
        print(f"  ✅ {len(samples)} サンプルを準備 (エラー: {errors})")
        
        # JSONLファイルに保存
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"  💾 保存: {output_path}")
        return samples
    
    def prepare_test_data(self, output_path: Path) -> List[Dict]:
        """テストデータを準備"""
        print("\n📦 テストデータを準備中...")
        
        samples = []
        errors = 0
        
        for _, row in tqdm(self.test_df.iterrows(), total=len(self.test_df)):
            try:
                image_path = self.get_image_path(row['file'], split="test")
                if not image_path.exists():
                    errors += 1
                    continue
                
                sample = self.create_qwen_format_sample(
                    image_path=image_path,
                    key_query=row['key_fix_text'],
                    bbox=None,
                    include_answer=False
                )
                sample['id'] = row['ID']
                sample['source'] = row['Source']
                samples.append(sample)
            except Exception as e:
                errors += 1
                continue
        
        print(f"  ✅ {len(samples)} サンプルを準備 (エラー: {errors})")
        
        # JSONLファイルに保存
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"  💾 保存: {output_path}")
        return samples
    
    def create_conversation_format(self, samples: List[Dict], output_path: Path):
        """会話形式のデータセットを作成（Qwen3-VL ファインチューニング用）"""
        print(f"\n💬 会話形式データを作成中...")
        
        conversations = []
        for sample in samples:
            conv = {
                "messages": [
                    {
                        "role": "system",
                        "content": sample["system"]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": sample["image"]},
                            {"type": "text", "text": sample["user"]}
                        ]
                    }
                ]
            }
            
            if "assistant" in sample:
                conv["messages"].append({
                    "role": "assistant",
                    "content": sample["assistant"]
                })
            
            conversations.append(conv)
        
        # JSONLファイルに保存
        with open(output_path, 'w', encoding='utf-8') as f:
            for conv in conversations:
                f.write(json.dumps(conv, ensure_ascii=False) + '\n')
        
        print(f"  💾 保存: {output_path}")
        return conversations
    
    def run(self, output_dir: str = "/data/processed"):
        """データセット準備を実行"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("=" * 60)
        print("🚀 VRD-IU Track B データセット準備")
        print("=" * 60)
        
        # データフレーム読み込み
        self.load_dataframes()
        
        # 各データセットを準備
        train_samples = self.prepare_training_data(output_path / "train.jsonl")
        val_samples = self.prepare_validation_data(output_path / "val.jsonl")
        test_samples = self.prepare_test_data(output_path / "test.jsonl")
        
        # 会話形式データを作成
        self.create_conversation_format(train_samples, output_path / "train_conversations.jsonl")
        self.create_conversation_format(val_samples, output_path / "val_conversations.jsonl")
        
        # サマリー
        print("\n" + "=" * 60)
        print("📊 データセット準備完了")
        print("=" * 60)
        print(f"トレーニング: {len(train_samples)} サンプル")
        print(f"バリデーション: {len(val_samples)} サンプル")
        print(f"テスト: {len(test_samples)} サンプル")
        print(f"出力先: {output_path}")
        
        return {
            "train": train_samples,
            "val": val_samples,
            "test": test_samples
        }


def main():
    """メイン処理"""
    import argparse
    
    parser = argparse.ArgumentParser(description="VRD-IU Track B Dataset Preparation")
    parser.add_argument("--data-dir", type=str, default="/data", help="データディレクトリ")
    parser.add_argument("--output-dir", type=str, default="/data/processed", help="出力ディレクトリ")
    args = parser.parse_args()
    
    preparer = VRDIUDatasetPreparer(data_dir=args.data_dir)
    preparer.run(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
