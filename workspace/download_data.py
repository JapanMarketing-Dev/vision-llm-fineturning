#!/usr/bin/env python3
"""
VRD-IU Track B - Kaggle Data Download Script
=============================================
Kaggle APIを使用してコンペティションデータをダウンロードし、
データ形式を確認するスクリプト。
"""

import os
import sys
import json
import zipfile
from pathlib import Path


def setup_kaggle_credentials():
    """Kaggle認証情報をセットアップ"""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    
    kaggle_json = kaggle_dir / "kaggle.json"
    
    # 環境変数から認証情報を取得
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    
    if username and key:
        credentials = {"username": username, "key": key}
        with open(kaggle_json, "w") as f:
            json.dump(credentials, f)
        os.chmod(kaggle_json, 0o600)
        print(f"✅ Kaggle認証情報を設定しました: {kaggle_json}")
    elif kaggle_json.exists():
        print(f"✅ 既存のKaggle認証情報を使用: {kaggle_json}")
    else:
        print("❌ Kaggle認証情報が見つかりません")
        print("   環境変数 KAGGLE_USERNAME, KAGGLE_KEY を設定してください")
        sys.exit(1)


def download_competition_data(competition: str, data_dir: Path):
    """コンペティションデータをダウンロード"""
    from kaggle.api.kaggle_api_extended import KaggleApi
    
    api = KaggleApi()
    api.authenticate()
    
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📥 コンペティションデータをダウンロード中: {competition}")
    print(f"   保存先: {data_dir}")
    
    try:
        # データファイル一覧を取得
        files = api.competition_list_files(competition)
        print(f"\n📁 ファイル一覧:")
        for f in files:
            print(f"   - {f.name} ({f.size})")
        
        # 全ファイルをダウンロード
        api.competition_download_files(competition, path=str(data_dir), quiet=False)
        print(f"\n✅ ダウンロード完了")
        
        # ZIPファイルを解凍
        for zip_file in data_dir.glob("*.zip"):
            print(f"\n📦 解凍中: {zip_file.name}")
            with zipfile.ZipFile(zip_file, 'r') as z:
                z.extractall(data_dir)
            print(f"✅ 解凍完了")
            
    except Exception as e:
        print(f"❌ エラー: {e}")
        raise


def analyze_data_structure(data_dir: Path):
    """データ構造を分析"""
    print("\n" + "=" * 60)
    print("📊 データ構造分析")
    print("=" * 60)
    
    # ディレクトリ構造を表示
    print("\n📁 ディレクトリ構造:")
    for item in sorted(data_dir.rglob("*")):
        if item.is_file():
            relative = item.relative_to(data_dir)
            size = item.stat().st_size
            print(f"   {relative} ({size:,} bytes)")
    
    # CSVファイルの分析
    import pandas as pd
    
    for csv_file in data_dir.glob("**/*.csv"):
        print(f"\n📄 {csv_file.name}:")
        try:
            df = pd.read_csv(csv_file)
            print(f"   行数: {len(df)}")
            print(f"   列: {list(df.columns)}")
            print(f"\n   サンプル (最初の3行):")
            print(df.head(3).to_string(index=False))
        except Exception as e:
            print(f"   読み込みエラー: {e}")
    
    # JSONファイルの分析
    for json_file in data_dir.glob("**/*.json"):
        print(f"\n📄 {json_file.name}:")
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            if isinstance(data, list):
                print(f"   件数: {len(data)}")
                if len(data) > 0:
                    print(f"   キー: {list(data[0].keys()) if isinstance(data[0], dict) else 'N/A'}")
                    print(f"\n   サンプル (最初の1件):")
                    print(f"   {json.dumps(data[0], indent=2, ensure_ascii=False)[:500]}")
            elif isinstance(data, dict):
                print(f"   キー: {list(data.keys())}")
        except Exception as e:
            print(f"   読み込みエラー: {e}")
    
    # 画像ファイルの分析
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    image_files = [f for f in data_dir.rglob("*") if f.suffix.lower() in image_extensions]
    
    if image_files:
        print(f"\n🖼️ 画像ファイル:")
        print(f"   総数: {len(image_files)}")
        
        # サンプル画像の情報
        from PIL import Image
        sample_images = image_files[:3]
        for img_path in sample_images:
            try:
                with Image.open(img_path) as img:
                    print(f"   - {img_path.name}: {img.size} ({img.mode})")
            except Exception as e:
                print(f"   - {img_path.name}: 読み込みエラー ({e})")


def main():
    """メイン処理"""
    print("=" * 60)
    print("🏆 VRD-IU Track B - Data Download")
    print("=" * 60)
    
    # 設定
    COMPETITION = "vrd-iu2024-trackb"
    DATA_DIR = Path("/data")
    
    # Kaggle認証
    setup_kaggle_credentials()
    
    # データダウンロード
    download_competition_data(COMPETITION, DATA_DIR)
    
    # データ構造分析
    analyze_data_structure(DATA_DIR)
    
    print("\n" + "=" * 60)
    print("✅ データダウンロード・分析完了")
    print("=" * 60)


if __name__ == "__main__":
    main()
