# VRD-IU 2024 Track B - Research Report
**最終更新**: 2025-12-11

## 1. 現在のアプローチと課題

### 1.1 現在のアプローチ
- **モデル**: Qwen3-VL-7B-Instruct + LoRA（Qwen2.5-VLから移行）
- **手法**: 最新VLMをDocument Groundingタスクにファインチューニング
- **Qwen2.5-VL結果**: MAP@0.5 = 0.42（100サンプル中42件がIoU≧0.5）
- **Qwen3-VL期待**: MAP@0.5 = 0.5-0.6（性能向上見込み）

### 1.2 根本的な問題点

| 問題 | 詳細 |
|------|------|
| **モデル選択ミス** | Qwen2.5-VLは汎用VLMであり、Document Grounding特化ではない |
| **アーキテクチャ限界** | VLMの座標出力はテキスト生成ベースで精度に限界 |
| **学習データ不足** | 6,229サンプルはVLMのファインチューニングには少ない |
| **出力形式の不安定** | JSON解析失敗が8%発生 |

### 1.3 試したが失敗したアプローチ
- **Florence-2**: transformersとの互換性問題で動作せず
- **Grounding DINO**: 文書のテキスト領域検出には不向き（画像全体を検出）

---

## 2. コンペティション分析

### 2.1 VRD-IU 2024 Track B 概要
- **タスク**: フォーム画像からキー情報のバウンディングボックスを予測
- **評価指標**: Mean Average Precision (MAP)
- **難易度**: Ground Truth bbox提供なし（Track Aとは異なる）
- **公式論文**: arxiv:2506.01388 "VRD-IU: Lessons from Visually Rich Document Intelligence and Understanding"

### 2.2 公開されている解法

#### Track B専用解法: Data Augmentation (arxiv:2502.06132)
- **論文**: "Enhancing Document Key Information Localization Through Data Augmentation"
- **著者**: Yue Dai
- **手法**: デジタル文書のトレーニングセットに手書き文書の外観をシミュレート
- **特徴**: データ拡張による汎化性能向上
- **コード**: 非公開

#### Track A 1位解法（参考）
- **論文**: arxiv:2502.07442 "Hierarchical Document Parsing via Large Margin Feature Matching and Heuristics"
- **精度**: 0.98904（Track A）
- **手法**: Large Margin Feature Matching + Heuristics
- **注意**: Track Aはbbox情報が事前提供される別タスク
- **コード**: https://github.com/ffyyytt/VRUID-AAAI-DAKiet

### 2.3 関連する最新手法

| 手法 | 論文 | 特徴 | 適用性 |
|------|------|------|--------|
| **LMDX** | ACL 2024 | LLMベース、Layout Encoding + Grounding | ⭐⭐⭐⭐⭐ |
| **STNet** | 2024 | End-to-end、Visual Grounding Token | ⭐⭐⭐⭐ |
| **ARIAL** | arxiv:2511.18192 | モジュラー、LLMプランナー | ⭐⭐⭐ |

### 2.4 キーインサイト
1. **VLM単体では不十分**: 上位解法は特徴マッチング、ヒューリスティック、データ拡張を組み合わせ
2. **Layout情報が重要**: LMDXのようにレイアウトエンコーディングが効果的
3. **OCRベースが現実的**: 文書の場合、OCRでテキスト+bboxを取得してからマッチングが確実

---

## 3. 最新アプローチ（2024-2025）

### 3.1 Document Visual Grounding 最新手法

| 手法 | 論文/会議 | mAP/精度 | 特徴 |
|------|-----------|----------|------|
| **ARIAL** | arxiv 2511.18192 | mAP 50.1 | モジュラーアーキテクチャ、LLMプランナー |
| **DocVAL** | arxiv 2511.22521 | mAP 82.4 | Chain-of-Thought蒸留、Gemma-3 12B |
| **DOGR** | ICCV 2025 | - | Visual Document Grounding特化 |
| **Qianfan-VL** | arxiv 2509.18189 | ANLS 94.75% | Domain Enhancement |

### 3.2 推奨モデル比較

| モデル | 特徴 | Bounding Box | VRAM | 適合度 |
|--------|------|--------------|------|--------|
| **Florence-2** | Microsoft、Grounding特化 | ✅ 直接出力 | 4-8GB | ⭐⭐⭐⭐⭐ |
| **Grounding DINO** | Open-set Detection | ✅ 高精度 | 4GB | ⭐⭐⭐⭐ |
| **LayoutLMv3** | Document Layout理解 | ✅ 要OCR | 2-4GB | ⭐⭐⭐⭐ |
| **DocTr** | Text Detection特化 | ✅ 直接出力 | 2GB | ⭐⭐⭐ |
| **DONUT** | OCR-free | ❌ 非対応 | 4GB | ⭐⭐ |
| Qwen2.5-VL | 汎用VLM | △ テキスト生成 | 8-16GB | ⭐⭐ |
| InternVL3 | 汎用VLM | △ 不安定報告あり | 16GB | ⭐⭐ |

---

## 4. 推奨アプローチ（優先度順）

### 4.1 アプローチA: OCR + テキストマッチング（最推奨）⭐

```
Stage 1: PaddleOCR/docTR → テキスト + Bounding Box 取得
Stage 2: キークエリとOCRテキストをマッチング → 対応するbboxを出力
```

**メリット**:
- 文書のテキスト位置特定に最適
- OCRの精度が高い（PaddleOCR、docTR）
- 確実にbboxが得られる
- 実装が比較的シンプル

**実装方法**:
```python
# 1. OCRでテキストとbboxを取得
from paddleocr import PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang='en')
results = ocr.ocr(image_path)

# 2. キークエリとOCRテキストをマッチング（fuzzy matching）
from fuzzywuzzy import fuzz
for bbox, (text, conf) in results:
    if fuzz.partial_ratio(key_query, text) > 80:
        return bbox
```

**期待精度**: MAP 0.6-0.8

### 4.2 アプローチB: LayoutLMv3 ファインチューニング

```
LayoutLMv3 + OCR → Token Classification → Entity Bounding Box
```

**メリット**:
- Document理解に特化したアーキテクチャ
- テキスト + レイアウト + 画像の統合
- FUNSD/CORDベンチマークで高性能

**期待精度**: MAP 0.7-0.85

### 4.3 アプローチC: Qwen2.5-VL改良（現行）

```
現行アプローチの改善:
- エポック数増加（5→10）
- データ拡張追加
- プロンプトエンジニアリング改善
```

**メリット**:
- 既存コードを活用可能
- 追加実装が少ない

**期待精度**: MAP 0.5-0.6

### 4.4 ❌ 試したが不適切だったアプローチ

| アプローチ | 問題点 |
|-----------|--------|
| Florence-2 | transformersバージョン互換性問題 |
| Grounding DINO | 文書テキスト検出に不向き（物体検出向け） |

---

## 5. 実装計画

### 5.1 優先度順の実装タスク（更新版）

| 優先度 | タスク | 期待精度 | 工数 | 状態 |
|--------|--------|----------|------|------|
| 🔴 **最優先** | OCR + テキストマッチング | MAP 0.6-0.8 | 2時間 | 未実装 |
| 🔴 高 | LayoutLMv3実装 | MAP 0.7-0.85 | 4時間 | 未実装 |
| 🟡 中 | Qwen2.5-VL改良（エポック増加） | MAP 0.5-0.6 | 2時間 | 一部完了 |
| ❌ | Florence-2 | - | - | 互換性問題 |
| ❌ | Grounding DINO | - | - | 不適切 |

### 5.2 OCR + テキストマッチング実装手順

```bash
# 1. PaddleOCRインストール（uvを使用）
cd /home/ubuntu/Documents/kaggle-vrd-iu-trackb
source .venv/bin/activate
uv pip install paddlepaddle paddleocr rapidfuzz python-Levenshtein

# 2. 評価実行（100サンプル）
cd workspace
python ocr_matching.py --val-csv ../data/val_dataframe.csv --image-dir ../data --num-samples 100

# 3. 全件評価（904サンプル）
python ocr_matching.py --val-csv ../data/val_dataframe.csv --image-dir ../data --num-samples 0
```

**注意**: PaddleOCRの文書前処理（UVDoc等）は座標ずれを起こすため無効化済み。

**処理フロー（改良版）**:

#### Stage 1: OCR
- PaddleOCRで画像内の全テキストとbboxを抽出
- 各テキストに信頼度スコア付与

#### Stage 2: 多段階マッチング（キー検出）
```
1. 完全一致 (score=100)
2. 部分文字列一致 (score=95)
3. トークン一致70%以上 (score=90×overlap)
4. Fuzzy matching:
   - ratio / partial_ratio / token_sort_ratio
   - 高品質: ≥85, 中品質: 70-85, 低品質: 50-70
5. セマンティック類似度（オプション）
   - sentence-transformersで埋め込み
   - コサイン類似度 ≥0.7
```

#### Stage 3: 空間ヒューリスティック（値検出）
```
フォームの構造ルール:
1. キーの右側（同じ行）→ 最優先
   - 条件: x > key_right, y差 < 高さ×1.5
   - スコア: 距離が近いほど高い + 縦のずれが小さいほど高い

2. キーの下（直下）→ 次点
   - 条件: y > key_bottom, x差 < 幅×1.5
   - スコア: 距離が近いほど高い + 横のずれが小さいほど高い

3. 右下方向 → フォールバック
```

#### Stage 4: マッチング品質判定
```python
class MatchQuality(Enum):
    EXACT = "exact"       # 完全一致 → 高信頼
    HIGH = "high"         # Fuzzy ≥85 → 信頼
    MEDIUM = "medium"     # Fuzzy 70-85 → 要確認
    LOW = "low"           # Fuzzy 50-70 → 低信頼
    SEMANTIC = "semantic" # セマンティックのみ → 追加検証推奨
    FALLBACK = "fallback" # 近傍検索 → 信頼度低
    NONE = "none"         # マッチなし → 予測不可
```

#### Stage 5: フォールバック戦略
```
1. キー未検出時:
   - 画像上部1/3で最も類似したテキストを返す
   - 部分一致スコア > 30 で採用

2. 値未検出時:
   - キー自体のbboxを返す（スコア×0.5）

3. 複数候補時:
   - 上位3つのキー候補を検討
   - キースコア×0.4 + 値スコア×0.6 で総合評価
```

#### 信頼度判定の基準
| 品質 | 推奨アクション |
|------|--------------|
| EXACT/HIGH | そのまま使用 |
| MEDIUM | 他の候補も検討 |
| LOW/SEMANTIC | 手動確認推奨 |
| FALLBACK/NONE | VLMでフォールバック |

### 5.3 LayoutLMv3実装手順

```bash
# 1. インストール
pip install transformers[torch] datasets seqeval

# 2. 実行
python layoutlm_train.py --train-csv data/train_dataframe.csv --epochs 3
python layoutlm_eval.py --val-csv data/val_dataframe.csv
```

---

## 6. リソース・参考文献

### 6.1 モデル・コード

| リソース | URL |
|----------|-----|
| Florence-2 | https://huggingface.co/microsoft/Florence-2-large |
| Grounding DINO | https://github.com/IDEA-Research/Grounded-SAM-2 |
| LayoutLMv3 | https://huggingface.co/microsoft/layoutlmv3-base |
| DocTr | https://github.com/mindee/doctr |
| VRD-IU 1位解法 | https://github.com/ffyyytt/VRUID-AAAI-DAKiet |

### 6.2 論文

- ARIAL: Agentic Reasoning for Interpretable Answer Localization (arxiv:2511.18192)
- DocVAL: Validated Chain-of-Thought Distillation (arxiv:2511.22521)
- Florence-2: Advancing a Unified Representation (Microsoft Research)
- Hierarchical Document Parsing via Large Margin Feature Matching (arxiv:2502.07442)

---

## 7. 結論

### 現在のアプローチの評価
- **MAP 0.42**は汎用VLMのファインチューニングとしては妥当だが、**コンペ上位には程遠い**
- Qwen2.5-VLは**Document Grounding特化ではない**ため、アプローチ自体に限界がある
- Florence-2、Grounding DINOは技術的問題で不適切と判明

### 推奨アクション（優先度順）
1. **OCR + テキストマッチング**（最優先・最推奨）
   - PaddleOCR/docTRでテキスト+bbox取得
   - キークエリとfuzzy matchingでbbox特定
2. **LayoutLMv3ファインチューニング**
   - Document理解特化モデル
3. Qwen2.5-VL改良（現行改善）

### 期待される改善
| アプローチ | 期待MAP | 実現可能性 |
|-----------|---------|-----------|
| OCR + マッチング | 0.6-0.8 | ⭐⭐⭐⭐⭐ |
| LayoutLMv3 | 0.7-0.85 | ⭐⭐⭐⭐ |
| Qwen2.5-VL改良 | 0.5-0.6 | ⭐⭐⭐ |

### 根本的な課題
- Track Bの上位解法は**データ拡張**や**特徴マッチング**を活用
- 汎用VLMの直接適用ではなく、**文書構造を理解した専用パイプライン**が必要
- **OCRベースのアプローチ**が文書タスクでは最も確実
