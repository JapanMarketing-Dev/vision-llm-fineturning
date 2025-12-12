# VRD-IU 2024 Track B - Form Key Information Localization

## 問題概要

**VRD-IU 2024 Track B**は、IJCAI 2024で開催されたドキュメント理解コンペティション。
フォーム画像から指定されたキー情報の位置（バウンディングボックス）を予測するタスク。

### タスク
- **入力**: ドキュメント画像 + キークエリ（例：「company name」「holder ACN/ARSN」）
- **出力**: ターゲット情報のバウンディングボックス座標 `[x, y, width, height]`
- **評価指標**: Mean Average Precision (MAP)

### 具体例
```
入力:
  - 画像: オーストラリアの法人開示書類スキャン画像
  - クエリ: "company name"

出力:
  - バウンディングボックス: [171.0, 121.0, 111.0, 91.0]
    （画像内の会社名が記載されている領域）
```

### データセット
| ファイル | 内容 | サンプル数 |
|----------|------|-----------|
| `train_images/` | トレーニング画像 | 535枚 |
| `val_images/` | バリデーション画像 | 76枚 |
| `test_images/` | テスト画像 | 146枚 |
| `handwritten_images/` | 手書きフォーム画像 | 50枚 |
| `train_dataframe.csv` | トレーニングアノテーション | 6,375件 |
| `val_dataframe.csv` | バリデーションアノテーション | 904件 |
| `test_hand_dataframe.csv` | テストクエリ | 2,336件 |

### キークエリ（12種類）
1. company name
2. company ACN/ARSN
3. substantial holder name
4. holder ACN/ARSN
5. There was a change in the interests of the substantial holder on
6. The previous notice was dated
7. The previous notice was given to the company on
8. class of securities
9. Previous notice Person's notes
10. Previous notice Voting power
11. Present notice Person's votes
12. Present notice Voting power

## 選定モデル

### メインモデル: Qwen3-VL-8B-Instruct ⭐
- HuggingFace: `Qwen/Qwen3-VL-8B-Instruct`
- VRAM使用量: 約16GB（BF16）/ 約8GB（4bit量子化）
- グラウンディング対応: ネイティブ対応、JSON形式でbbox出力
- 特徴: 
  - 256Kコンテキスト（最大1Mトークン対応）
  - 32言語OCR
  - 高精度な空間・時間推論（Interleaved-MRoPE）
  - Visual Agent機能
- 要件: transformers >= 4.57.0

### 選定理由
- 2025年9月リリースの最新VLMモデル
- Qwen2.5-VLからの大幅な性能向上
- 文書理解・グラウンディングに優れた性能

## プロジェクト構成

```
kaggle-vrd-iu-trackb/
├── docker-compose.yml      # Docker Compose設定
├── Dockerfile              # Dockerイメージ定義
├── .env                    # 環境変数（HF_TOKEN, Kaggle認証）
├── workspace/
│   ├── download_data.py    # Kaggleデータダウンロード
│   ├── prepare_dataset.py  # データセット前処理
│   ├── finetune.py         # LoRAファインチューニング
│   ├── inference.py        # ハイブリッド推論スクリプト
│   └── submit.py           # Kaggle提出ファイル生成
├── data/                   # コンペデータ
│   ├── train_images/
│   ├── val_images/
│   ├── test_images/
│   ├── handwritten_images/
│   ├── train_dataframe.csv
│   ├── val_dataframe.csv
│   ├── test_hand_dataframe.csv
│   └── processed/          # 前処理済みデータ
├── outputs/                # ファインチューニング出力
└── README.md
```

## 使用方法

### 1. Docker環境の起動

```bash
# Dockerイメージをビルド
docker compose build

# コンテナを起動
docker compose up -d vrd-iu

# コンテナに入る
docker compose exec vrd-iu bash
```

### 2. データのダウンロード（完了済み）

```bash
python download_data.py
```

### 3. データセット前処理

```bash
python prepare_dataset.py --data-dir /data --output-dir /data/processed
```

### 4. ファインチューニング

```bash
python finetune.py \
    --model Qwen/Qwen2.5-VL-7B-Instruct \
    --epochs 3 \
    --batch-size 1 \
    --learning-rate 2e-4 \
    --lora-r 16 \
    --output-dir /outputs
```

### 5. 推論

```bash
python inference.py \
    --test-data /data/processed/test.jsonl \
    --image-dir /data \
    --output /outputs/predictions.json \
    --model Qwen/Qwen2.5-VL-7B-Instruct \
    --lora-path /outputs/lora_adapter
```

### 6. 提出ファイル生成

```bash
python submit.py \
    --predictions /outputs/predictions.json \
    --output /outputs/submission.csv
```

## 技術スタック

- **ベースモデル**: Qwen/Qwen3-VL-7B-Instruct
- **ファインチューニング**: PEFT (LoRA)
- **フレームワーク**: transformers (>=4.57.0), accelerate, bitsandbytes, peft
- **環境**: Docker + NVIDIA GPU (40GB VRAM)

## 精度向上戦略

1. **Qwen3-VLファインチューニング**: 最新VLMでタスク特化学習
2. **LoRAファインチューニング**: 効率的なパラメータ調整
3. **データ拡張**: 回転、スケール変更、ノイズ追加
4. **プロンプトエンジニアリング**: 最適なプロンプト設計

## 試行錯誤の記録

### 2025-12-11: プロジェクト開始
- Docker環境構築完了
- Qwen2.5-VL-7B + Grounding DINOのハイブリッドアプローチを採用
- 40GB VRAMで両モデルを同時使用可能
- データセット分析完了:
  - トレーニング: 535画像、6,375アノテーション（12種類のキークエリ）
  - バリデーション: 76画像、904アノテーション
  - テスト: 196画像（test + handwritten）、2,336クエリ
- バウンディングボックス形式: `[x, y, width, height]`（左上座標 + 幅・高さ）
- 画像サイズ: 約596x842ピクセル（A4比率）

### 2025-12-11: ファインチューニング実験

#### ベースモデル（Qwen2.5-VL-7B-Instruct、未調整）
- MAP@0.5: 0.0000
- 平均IoU: 0.0000
- 問題: モデルがタスクを理解していない、座標がずれる

#### ファインチューニング v1（500サンプル、2エポック）
- MAP@0.5: 0.3400
- 平均IoU: 0.1188
- True Positives: 17/50 (34%)
- 損失: 18.7 → 6.9

#### ファインチューニング v2（全データ6,229サンプル、3エポック）🏆
- **MAP@0.5: 0.4200** (+23.5%改善)
- **平均IoU: 0.4158** (+250%改善)
- **True Positives: 42/100 (42%)**
- 損失: 18.8 → 6.96
- トレーニング時間: 約2時間

高いIoUを達成したサンプル:
| クエリ | IoU |
|--------|-----|
| substantial holder name | 0.904 |
| address/contact detail | 0.896 |
| class of securities | 0.861 |
| Previous notice Voting power | 0.858 |
| class of securities | 0.846 |
| address/contact detail | 0.777 |
| substantial holder name | 0.754 |
| substantial holder name | 0.752 |
| company name | 0.750 |
| present address | 0.748 |

### 精度向上の結果まとめ

| モデル | MAP@0.5 | 平均IoU | True Positives |
|--------|---------|---------|----------------|
| ベースモデル（未調整） | 0.0000 | 0.0000 | 0/50 |
| v1（500サンプル、2epoch） | 0.3400 | 0.1188 | 17/50 (34%) |
| **v2（全データ、3epoch）** | **0.4200** | **0.4158** | **42/100 (42%)** |

#### 今後の改善方向性
1. ~~より多くのサンプル（全6,375サンプル）でトレーニング~~ ✅完了
2. ~~より多くのエポック（3-5エポック）~~ ✅完了
3. ~~Grounding DINOとのアンサンブル~~ ❌不適切（文書テキスト検出には向かない）
4. ~~Florence-2ファインチューニング~~ ❌互換性問題
5. **OCR + テキストマッチング** 🔄検証中

### 2025-12-11: アプローチ再評価

#### 失敗したアプローチ
| アプローチ | 問題点 |
|-----------|--------|
| Florence-2 | transformersとの互換性問題で動作せず |
| Grounding DINO | 文書テキスト検出に不向き（物体検出向け） |

#### 試行: OCR + テキストマッチング ❌
VRD-IU 2024の公式論文を調査してOCRベースを試行したが、**期待より低い精度**。

| 指標 | 結果 |
|------|------|
| MAP@0.5 | 0.1800 |
| 平均IoU | 0.1237 |
| キー検出率 | 100% |
| 値検出率 | 100% |

**問題点**: キー/値は検出できるが、フォーム構造が複雑で空間ヒューリスティックでは正確なbbox特定が困難。

**結論**: VLMファインチューニングが最良のアプローチ。

### 2025-12-11: Qwen3-VLへ移行
Qwen2.5-VL (MAP 0.42) の結果を踏まえ、より高性能な**Qwen3-VL-7B-Instruct**に移行。

**Qwen3-VLの利点**:
- 2025年9月リリースの最新モデル
- 強化された視覚理解・空間推論
- 改良されたOCR（32言語対応）
- より正確なバウンディングボックス出力

**実行コマンド**:
```bash
# transformersアップデート（4.57.0以上必要）
cd /home/ubuntu/Documents/kaggle-vrd-iu-trackb
source .venv/bin/activate
uv pip install --upgrade transformers>=4.57.0

# ファインチューニング
cd workspace
python quick_finetune.py --train-csv ../data/train_dataframe.csv --image-dir ../data/train_images --num-samples 0 --epochs 3 --output-dir ../outputs/qwen3_lora

# 評価
python evaluate.py --val-csv ../data/val_dataframe.csv --image-dir ../data --num-samples 100 --lora-path ../outputs/qwen3_lora --debug
```
