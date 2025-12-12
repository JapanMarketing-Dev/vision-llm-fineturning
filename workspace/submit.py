#!/usr/bin/env python3
"""
VRD-IU Track B - Kaggle Submission Script
==========================================
予測結果からKaggle提出用CSVファイルを生成するスクリプト。
"""

import os
import json
import argparse
from pathlib import Path

import pandas as pd


def convert_predictions_to_submission(predictions_path: str, output_path: str):
    """予測結果をKaggle提出形式に変換"""
    print("=" * 60)
    print("📤 Kaggle提出ファイル生成")
    print("=" * 60)
    
    # 予測結果をロード
    with open(predictions_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    
    print(f"📥 予測数: {len(predictions)}")
    
    # 提出形式に変換
    # 形式: ID, Label
    # Label: [[x, y, width, height]]
    
    submission_rows = []
    for pred in predictions:
        pred_id = pred.get("id")
        bbox = pred.get("bbox", [0, 0, 10, 10])
        
        # [[x, y, width, height]] 形式の文字列
        label = f"[[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]]"
        
        submission_rows.append({
            "ID": pred_id,
            "Label": label,
        })
    
    # DataFrameに変換
    submission_df = pd.DataFrame(submission_rows)
    
    # CSVに保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(output_path, index=False)
    
    print(f"✅ 提出ファイルを保存: {output_path}")
    print(f"   行数: {len(submission_df)}")
    
    # サンプル表示
    print("\n📄 サンプル (最初の5行):")
    print(submission_df.head().to_string(index=False))
    
    return submission_df


def submit_to_kaggle(submission_path: str, competition: str = "vrd-iu2024-trackb", message: str = ""):
    """Kaggleに提出（実行しない）"""
    print("\n" + "=" * 60)
    print("🚀 Kaggle提出")
    print("=" * 60)
    
    print(f"提出ファイル: {submission_path}")
    print(f"コンペティション: {competition}")
    print(f"メッセージ: {message or '(なし)'}")
    
    print("\n📌 提出コマンド:")
    print(f"   kaggle competitions submit -c {competition} -f {submission_path} -m \"{message}\"")
    
    # 実際の提出は行わない
    print("\n⚠️ 実際の提出は手動で行ってください")


def main():
    """メイン処理"""
    parser = argparse.ArgumentParser(description="VRD-IU Track B Submission")
    parser.add_argument("--predictions", type=str, default="/outputs/predictions.json", help="予測結果JSONパス")
    parser.add_argument("--output", type=str, default="/outputs/submission.csv", help="提出CSVパス")
    parser.add_argument("--submit", action="store_true", help="Kaggleに提出する")
    parser.add_argument("--message", type=str, default="Qwen3-VL + Grounding DINO hybrid", help="提出メッセージ")
    args = parser.parse_args()
    
    # 提出ファイル生成
    convert_predictions_to_submission(args.predictions, args.output)
    
    # 提出
    if args.submit:
        submit_to_kaggle(args.output, message=args.message)
    else:
        print("\n💡 提出するには --submit オプションを追加してください")


if __name__ == "__main__":
    main()
