#!/usr/bin/env python3
"""
OCR + テキストマッチングによるDocument Key Information Localization

改良版アプローチ:
1. PaddleOCRで画像からテキスト + bboxを抽出
2. 多段階マッチング（完全一致 → Fuzzy → セマンティック）
3. マッチング品質スコアで信頼度判定
4. 空間的ヒューリスティックで値を特定
5. フォールバック戦略（複数候補、近傍検索）
"""

import os
import re
import json
import argparse
from typing import List, Dict, Tuple, Optional, NamedTuple
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

try:
    from paddleocr import PaddleOCR
    HAS_PADDLEOCR = True
except ImportError:
    HAS_PADDLEOCR = False
    print("Warning: PaddleOCRがインストールされていません。pip install paddlepaddle paddleocr")

try:
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
except ImportError:
    from fuzzywuzzy import fuzz
    Levenshtein = None

# セマンティック類似度（オプション）
try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except ImportError:
    HAS_SBERT = False


class MatchQuality(Enum):
    """マッチング品質レベル"""
    EXACT = "exact"           # 完全一致
    HIGH = "high"             # 高品質（fuzzy > 85）
    MEDIUM = "medium"         # 中品質（fuzzy 70-85）
    LOW = "low"               # 低品質（fuzzy 50-70）
    SEMANTIC = "semantic"     # セマンティックマッチのみ
    FALLBACK = "fallback"     # フォールバック（近傍検索）
    NONE = "none"             # マッチなし


@dataclass
class BBox:
    """Bounding box [x, y, width, height]"""
    x: float
    y: float
    w: float
    h: float
    
    def to_list(self) -> List[float]:
        return [self.x, self.y, self.w, self.h]
    
    def center(self) -> Tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)
    
    def right_edge(self) -> float:
        return self.x + self.w
    
    def bottom_edge(self) -> float:
        return self.y + self.h
    
    def area(self) -> float:
        return self.w * self.h


@dataclass
class OCRResult:
    """OCR結果"""
    text: str
    bbox: BBox
    confidence: float


@dataclass
class MatchResult:
    """マッチング結果"""
    bbox: Optional[BBox]
    quality: MatchQuality
    score: float  # 0-100
    key_found: bool
    value_found: bool
    debug_info: Dict = field(default_factory=dict)


class DocumentOCR:
    """文書OCR処理クラス"""
    
    def __init__(self, lang: str = 'en'):
        if not HAS_PADDLEOCR:
            raise ImportError("PaddleOCRがインストールされていません")
        
        # 環境変数設定
        import os
        os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'
        
        # PaddleOCR初期化（文書前処理を無効化して座標ずれを防ぐ）
        self.ocr = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,  # 方向分類無効
            use_doc_unwarping=False,  # 歪み補正無効
            use_textline_orientation=False  # テキスト行方向検出無効
        )
    
    def extract(self, image_path: str) -> List[OCRResult]:
        """画像からテキストとbboxを抽出（新しいAPI対応）"""
        # 新しいpredict APIを使用
        results = self.ocr.predict(image_path)
        
        if results is None or len(results) == 0:
            return []
        
        ocr_results = []
        for result in results:
            # 新しいAPIの結果構造
            texts = result.get('rec_texts', [])
            scores = result.get('rec_scores', [])
            polys = result.get('dt_polys', []) or result.get('rec_polys', [])
            
            if not texts or not polys:
                continue
            
            for i, (text, poly) in enumerate(zip(texts, polys)):
                confidence = scores[i] if i < len(scores) else 0.0
                
                # ポリゴンから[x, y, w, h]形式に変換
                # poly: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                try:
                    poly_arr = np.array(poly)
                    x1 = int(poly_arr[:, 0].min())
                    y1 = int(poly_arr[:, 1].min())
                    x2 = int(poly_arr[:, 0].max())
                    y2 = int(poly_arr[:, 1].max())
                    
                    bbox = BBox(x=x1, y=y1, w=x2-x1, h=y2-y1)
                    ocr_results.append(OCRResult(text=text, bbox=bbox, confidence=confidence))
                except Exception as e:
                    continue
        
        return ocr_results


class AdvancedKeyValueMatcher:
    """改良版キー-値マッチングクラス
    
    機能:
    1. 多段階マッチング（完全一致 → トークン一致 → Fuzzy → セマンティック）
    2. マッチング品質スコア算出
    3. 空間的ヒューリスティックによる値検索
    4. 複数フォールバック戦略
    """
    
    def __init__(
        self, 
        fuzzy_threshold_high: int = 85,
        fuzzy_threshold_medium: int = 70,
        fuzzy_threshold_low: int = 50,
        use_semantic: bool = False,
        semantic_threshold: float = 0.7
    ):
        self.fuzzy_threshold_high = fuzzy_threshold_high
        self.fuzzy_threshold_medium = fuzzy_threshold_medium
        self.fuzzy_threshold_low = fuzzy_threshold_low
        self.use_semantic = use_semantic and HAS_SBERT
        self.semantic_threshold = semantic_threshold
        
        if self.use_semantic:
            print("セマンティックモデルをロード中...")
            self.sbert = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.sbert = None
    
    def _normalize_text(self, text: str) -> str:
        """テキスト正規化"""
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)  # 連続空白を1つに
        text = re.sub(r'[^\w\s]', '', text)  # 記号除去
        return text
    
    def _tokenize(self, text: str) -> set:
        """トークン化"""
        return set(self._normalize_text(text).split())
    
    def _token_overlap(self, text1: str, text2: str) -> float:
        """トークンの重複率"""
        tokens1 = self._tokenize(text1)
        tokens2 = self._tokenize(text2)
        if not tokens1 or not tokens2:
            return 0.0
        intersection = tokens1 & tokens2
        return len(intersection) / min(len(tokens1), len(tokens2))
    
    def _calculate_match_score(self, key_query: str, ocr_text: str) -> Tuple[float, MatchQuality]:
        """マッチスコアと品質を計算"""
        key_norm = self._normalize_text(key_query)
        text_norm = self._normalize_text(ocr_text)
        
        # 1. 完全一致
        if key_norm == text_norm:
            return 100.0, MatchQuality.EXACT
        
        # 2. 部分文字列一致
        if key_norm in text_norm or text_norm in key_norm:
            return 95.0, MatchQuality.HIGH
        
        # 3. トークン一致（70%以上のトークンが一致）
        token_overlap = self._token_overlap(key_query, ocr_text)
        if token_overlap >= 0.7:
            return 90.0 * token_overlap, MatchQuality.HIGH
        
        # 4. Fuzzy matching
        ratio = fuzz.ratio(key_norm, text_norm)
        partial_ratio = fuzz.partial_ratio(key_norm, text_norm)
        token_sort_ratio = fuzz.token_sort_ratio(key_norm, text_norm)
        fuzzy_score = max(ratio, partial_ratio, token_sort_ratio)
        
        if fuzzy_score >= self.fuzzy_threshold_high:
            return fuzzy_score, MatchQuality.HIGH
        elif fuzzy_score >= self.fuzzy_threshold_medium:
            return fuzzy_score, MatchQuality.MEDIUM
        elif fuzzy_score >= self.fuzzy_threshold_low:
            return fuzzy_score, MatchQuality.LOW
        
        return fuzzy_score, MatchQuality.NONE
    
    def _semantic_match(self, key_query: str, ocr_texts: List[str]) -> Tuple[int, float]:
        """セマンティック類似度でマッチング"""
        if not self.use_semantic or not ocr_texts:
            return -1, 0.0
        
        embeddings = self.sbert.encode([key_query] + ocr_texts)
        query_emb = embeddings[0]
        text_embs = embeddings[1:]
        
        # コサイン類似度
        similarities = np.dot(text_embs, query_emb) / (
            np.linalg.norm(text_embs, axis=1) * np.linalg.norm(query_emb)
        )
        
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        if best_score >= self.semantic_threshold:
            return best_idx, best_score
        return -1, best_score
    
    def find_key_matches(
        self, 
        key_query: str, 
        ocr_results: List[OCRResult]
    ) -> List[Tuple[OCRResult, float, MatchQuality]]:
        """キークエリにマッチするOCR結果を全て見つける（スコア順）"""
        matches = []
        
        for ocr in ocr_results:
            score, quality = self._calculate_match_score(key_query, ocr.text)
            if quality != MatchQuality.NONE:
                matches.append((ocr, score, quality))
        
        # スコアでソート
        matches.sort(key=lambda x: x[1], reverse=True)
        
        # セマンティックマッチを追加（Fuzzyで見つからない場合）
        if not matches and self.use_semantic:
            idx, sem_score = self._semantic_match(
                key_query, 
                [ocr.text for ocr in ocr_results]
            )
            if idx >= 0:
                matches.append((
                    ocr_results[idx], 
                    sem_score * 100, 
                    MatchQuality.SEMANTIC
                ))
        
        return matches
    
    def find_value_for_key(
        self, 
        key_ocr: OCRResult, 
        ocr_results: List[OCRResult],
        image_width: int = 600,
        image_height: int = 850
    ) -> List[Tuple[OCRResult, float]]:
        """キーに対応する値候補を空間的に検索（スコア付き）
        
        空間ヒューリスティック:
        1. 右方向（同じ行）: 最優先
        2. 下方向（直下）: 次点
        3. 右下方向: フォールバック
        """
        key_bbox = key_ocr.bbox
        key_center = key_bbox.center()
        key_right = key_bbox.right_edge()
        key_bottom = key_bbox.bottom_edge()
        
        candidates = []
        
        for ocr in ocr_results:
            # 自分自身は除外
            if ocr.text == key_ocr.text and ocr.bbox.x == key_ocr.bbox.x:
                continue
            
            val_bbox = ocr.bbox
            val_center = val_bbox.center()
            
            # 相対位置を計算
            dx = val_bbox.x - key_right
            dy = val_bbox.y - key_bbox.y
            y_diff = abs(val_center[1] - key_center[1])
            x_diff = abs(val_center[0] - key_center[0])
            
            # スコア計算（高いほど良い候補）
            score = 0.0
            direction = ""
            
            # 右方向（同じ行）- 最優先
            if dx > -20 and dx < 400 and y_diff < key_bbox.h * 1.5:
                # 近いほど高スコア、縦方向のずれが小さいほど高スコア
                distance_score = max(0, 100 - dx * 0.3)
                alignment_score = max(0, 50 - y_diff * 2)
                score = distance_score + alignment_score + 50  # ベースボーナス
                direction = "right"
            
            # 下方向（直下）
            elif dy > 0 and dy < 80 and x_diff < key_bbox.w * 1.5:
                distance_score = max(0, 80 - dy * 1.0)
                alignment_score = max(0, 40 - x_diff * 0.5)
                score = distance_score + alignment_score + 30
                direction = "below"
            
            # 右下方向（フォールバック）
            elif dx > 0 and dy > 0 and dx < 300 and dy < 100:
                distance = np.sqrt(dx**2 + dy**2)
                score = max(0, 60 - distance * 0.3)
                direction = "below-right"
            
            if score > 0:
                candidates.append((ocr, score, direction))
        
        # スコアでソート
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [(c[0], c[1]) for c in candidates]
    
    def predict(
        self, 
        key_query: str, 
        ocr_results: List[OCRResult],
        image_width: int = 600,
        image_height: int = 850
    ) -> MatchResult:
        """キークエリに対応する値のbboxを予測（詳細な結果を返す）"""
        
        debug_info = {
            "key_query": key_query,
            "total_ocr_results": len(ocr_results)
        }
        
        # Step 1: キーの位置を特定
        key_matches = self.find_key_matches(key_query, ocr_results)
        
        if not key_matches:
            # キーが全く見つからない場合
            debug_info["key_matches"] = 0
            
            # フォールバック: 画像の上部1/3で最も類似したテキスト
            top_ocrs = [o for o in ocr_results if o.bbox.y < image_height / 3]
            if top_ocrs:
                best_score = 0
                best_ocr = None
                for ocr in top_ocrs:
                    score = fuzz.partial_ratio(key_query.lower(), ocr.text.lower())
                    if score > best_score:
                        best_score = score
                        best_ocr = ocr
                if best_ocr and best_score > 30:
                    return MatchResult(
                        bbox=best_ocr.bbox,
                        quality=MatchQuality.FALLBACK,
                        score=best_score,
                        key_found=False,
                        value_found=False,
                        debug_info=debug_info
                    )
            
            return MatchResult(
                bbox=None,
                quality=MatchQuality.NONE,
                score=0,
                key_found=False,
                value_found=False,
                debug_info=debug_info
            )
        
        # Step 2: 各キー候補に対して値を検索
        best_result = None
        best_total_score = 0
        
        for key_ocr, key_score, key_quality in key_matches[:3]:  # 上位3候補を検討
            value_candidates = self.find_value_for_key(
                key_ocr, ocr_results, image_width, image_height
            )
            
            if value_candidates:
                value_ocr, value_score = value_candidates[0]
                total_score = key_score * 0.4 + value_score * 0.6
                
                if total_score > best_total_score:
                    best_total_score = total_score
                    best_result = MatchResult(
                        bbox=value_ocr.bbox,
                        quality=key_quality,
                        score=total_score,
                        key_found=True,
                        value_found=True,
                        debug_info={
                            **debug_info,
                            "key_text": key_ocr.text,
                            "key_score": key_score,
                            "value_text": value_ocr.text,
                            "value_score": value_score
                        }
                    )
        
        if best_result:
            return best_result
        
        # Step 3: 値が見つからない場合、キー自体を返す
        key_ocr, key_score, key_quality = key_matches[0]
        return MatchResult(
            bbox=key_ocr.bbox,
            quality=key_quality,
            score=key_score * 0.5,  # 値が見つからないのでスコア減
            key_found=True,
            value_found=False,
            debug_info={
                **debug_info,
                "key_text": key_ocr.text,
                "key_score": key_score,
                "note": "value_not_found_using_key_bbox"
            }
        )


# 後方互換性のためのエイリアス
class KeyValueMatcher(AdvancedKeyValueMatcher):
    """後方互換性のためのエイリアス"""
    
    def __init__(self, fuzzy_threshold: int = 70):
        super().__init__(
            fuzzy_threshold_high=85,
            fuzzy_threshold_medium=fuzzy_threshold,
            fuzzy_threshold_low=50,
            use_semantic=False
        )
    
    def find_key_position(self, key_query: str, ocr_results: List[OCRResult]) -> Optional[OCRResult]:
        """後方互換性メソッド"""
        matches = self.find_key_matches(key_query, ocr_results)
        return matches[0][0] if matches else None
    
    def predict(self, key_query: str, ocr_results: List[OCRResult]) -> Optional[BBox]:
        """後方互換性メソッド"""
        result = super().predict(key_query, ocr_results)
        return result.bbox


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """IoUを計算 [x, y, w, h]形式"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # 交差領域の計算
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    inter_area = (xi2 - xi1) * (yi2 - yi1)
    
    # 和領域の計算
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def evaluate(
    val_csv_path: str,
    image_dir: str,
    num_samples: int = 0,
    iou_threshold: float = 0.5,
    use_semantic: bool = False,
    debug: bool = False
) -> Dict:
    """評価を実行（改良版）"""
    
    print("=" * 60)
    print("OCR + テキストマッチング評価（改良版）")
    print("=" * 60)
    
    # データ読み込み
    df = pd.read_csv(val_csv_path)
    if num_samples > 0:
        df = df.head(num_samples)
    
    print(f"評価サンプル数: {len(df)}")
    
    # OCR初期化
    print("OCRモデル初期化中...")
    doc_ocr = DocumentOCR(lang='en')
    matcher = AdvancedKeyValueMatcher(
        fuzzy_threshold_high=85,
        fuzzy_threshold_medium=70,
        fuzzy_threshold_low=50,
        use_semantic=use_semantic,
        semantic_threshold=0.7
    )
    
    # 画像ごとにOCR結果をキャッシュ
    ocr_cache = {}
    
    results = []
    correct_at_threshold = 0
    total_iou = 0
    
    # マッチング品質統計
    quality_stats = {q.value: 0 for q in MatchQuality}
    key_found_count = 0
    value_found_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="評価中"):
        file_name = row['file']
        key_query = row['key_fix_text']
        gt_bbox_str = row['label(bbox)']
        
        # Ground truth bbox
        try:
            gt_bbox = json.loads(gt_bbox_str)
        except:
            gt_bbox = eval(gt_bbox_str)
        
        # 画像パス（絶対パスに変換）
        image_dir_abs = os.path.abspath(image_dir)
        image_path = os.path.join(image_dir_abs, file_name)
        if not os.path.exists(image_path):
            # val_images等のサブディレクトリを探す
            for subdir in ['val_images', 'train_images', 'test_images']:
                alt_path = os.path.join(image_dir_abs, subdir, file_name)
                if os.path.exists(alt_path):
                    image_path = alt_path
                    break
        
        if not os.path.exists(image_path):
            if debug:
                print(f"画像が見つかりません: {file_name}")
            results.append({
                'file': file_name,
                'key': key_query,
                'gt_bbox': gt_bbox,
                'pred_bbox': None,
                'iou': 0.0,
                'correct': False,
                'quality': MatchQuality.NONE.value,
                'key_found': False,
                'value_found': False
            })
            continue
        
        # OCR実行（キャッシュ利用）
        if file_name not in ocr_cache:
            try:
                ocr_cache[file_name] = doc_ocr.extract(image_path)
            except Exception as e:
                if debug:
                    print(f"OCRエラー: {file_name}: {e}")
                results.append({
                    'file': file_name,
                    'key': key_query,
                    'gt_bbox': gt_bbox,
                    'pred_bbox': None,
                    'iou': 0.0,
                    'correct': False,
                    'quality': MatchQuality.NONE.value,
                    'key_found': False,
                    'value_found': False
                })
                continue
        
        ocr_results = ocr_cache[file_name]
        
        # 画像サイズ取得
        try:
            with Image.open(image_path) as img:
                img_width, img_height = img.size
        except:
            img_width, img_height = 600, 850
        
        # 予測
        match_result = matcher.predict(key_query, ocr_results, img_width, img_height)
        
        # 統計更新
        quality_stats[match_result.quality.value] += 1
        if match_result.key_found:
            key_found_count += 1
        if match_result.value_found:
            value_found_count += 1
        
        if match_result.bbox is None:
            if debug:
                print(f"予測失敗: {file_name} - {key_query}")
            results.append({
                'file': file_name,
                'key': key_query,
                'gt_bbox': gt_bbox,
                'pred_bbox': None,
                'iou': 0.0,
                'correct': False,
                'quality': match_result.quality.value,
                'key_found': match_result.key_found,
                'value_found': match_result.value_found,
                'match_score': match_result.score
            })
            continue
        
        pred_bbox_list = match_result.bbox.to_list()
        
        # IoU計算
        iou = calculate_iou(pred_bbox_list, gt_bbox)
        correct = iou >= iou_threshold
        
        if correct:
            correct_at_threshold += 1
        total_iou += iou
        
        results.append({
            'file': file_name,
            'key': key_query,
            'gt_bbox': gt_bbox,
            'pred_bbox': pred_bbox_list,
            'iou': iou,
            'correct': correct,
            'quality': match_result.quality.value,
            'key_found': match_result.key_found,
            'value_found': match_result.value_found,
            'match_score': match_result.score
        })
        
        if debug and iou < 0.3:
            print(f"Low IoU: {file_name} - {key_query}")
            print(f"  GT: {gt_bbox}, Pred: {pred_bbox_list}, IoU: {iou:.4f}")
            print(f"  Quality: {match_result.quality.value}, Score: {match_result.score:.1f}")
            if match_result.debug_info:
                print(f"  Debug: {match_result.debug_info}")
    
    # 統計計算
    valid_results = [r for r in results if r['pred_bbox'] is not None]
    total_valid = len(valid_results)
    
    map_score = correct_at_threshold / len(df) if len(df) > 0 else 0
    avg_iou = total_iou / len(df) if len(df) > 0 else 0
    
    print("\n" + "=" * 60)
    print("評価結果")
    print("=" * 60)
    print(f"総サンプル数: {len(df)}")
    print(f"有効予測数: {total_valid}")
    print(f"予測失敗: {len(df) - total_valid}")
    print(f"\n🎯 MAP@{iou_threshold}: {map_score:.4f}")
    print(f"📊 平均IoU: {avg_iou:.4f}")
    
    print("\n" + "-" * 40)
    print("マッチング品質分布")
    print("-" * 40)
    for quality, count in quality_stats.items():
        pct = count / len(df) * 100 if len(df) > 0 else 0
        bar = "█" * int(pct / 5)
        print(f"  {quality:12}: {count:4} ({pct:5.1f}%) {bar}")
    
    print(f"\n  キー検出率: {key_found_count}/{len(df)} ({key_found_count/len(df)*100:.1f}%)")
    print(f"  値検出率:   {value_found_count}/{len(df)} ({value_found_count/len(df)*100:.1f}%)")
    
    # IoU分布
    ious = [r['iou'] for r in results]
    if ious:
        print("\n" + "-" * 40)
        print("IoU分布")
        print("-" * 40)
        for threshold in [0.3, 0.5, 0.7, 0.9]:
            count = sum(1 for iou in ious if iou >= threshold)
            pct = count / len(ious) * 100
            bar = "█" * int(pct / 5)
            print(f"  IoU >= {threshold}: {count:4}/{len(ious)} ({pct:5.1f}%) {bar}")
    
    # 品質別のIoU
    print("\n" + "-" * 40)
    print("品質別の平均IoU")
    print("-" * 40)
    for quality in MatchQuality:
        quality_results = [r for r in results if r['quality'] == quality.value and r['pred_bbox'] is not None]
        if quality_results:
            avg_quality_iou = sum(r['iou'] for r in quality_results) / len(quality_results)
            correct_count = sum(1 for r in quality_results if r['correct'])
            print(f"  {quality.value:12}: Avg IoU={avg_quality_iou:.3f}, Correct={correct_count}/{len(quality_results)}")
    
    print("=" * 60)
    
    return {
        'map': map_score,
        'avg_iou': avg_iou,
        'total_samples': len(df),
        'valid_predictions': total_valid,
        'key_found_rate': key_found_count / len(df) if len(df) > 0 else 0,
        'value_found_rate': value_found_count / len(df) if len(df) > 0 else 0,
        'quality_stats': quality_stats,
        'results': results
    }


def main():
    parser = argparse.ArgumentParser(description='OCR + テキストマッチング評価（改良版）')
    parser.add_argument('--val-csv', type=str, 
                        default='data/val_dataframe.csv',
                        help='検証データCSVパス')
    parser.add_argument('--image-dir', type=str, 
                        default='data',
                        help='画像ディレクトリ')
    parser.add_argument('--num-samples', type=int, default=100,
                        help='評価サンプル数 (0=全件)')
    parser.add_argument('--iou-threshold', type=float, default=0.5,
                        help='IoU閾値')
    parser.add_argument('--use-semantic', action='store_true',
                        help='セマンティック類似度を使用')
    parser.add_argument('--debug', action='store_true',
                        help='デバッグモード')
    
    args = parser.parse_args()
    
    result = evaluate(
        val_csv_path=args.val_csv,
        image_dir=args.image_dir,
        num_samples=args.num_samples,
        iou_threshold=args.iou_threshold,
        use_semantic=args.use_semantic,
        debug=args.debug
    )
    
    # 結果をJSONで保存
    output_path = Path(args.val_csv).parent / "ocr_matching_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        # results内のbboxをシリアライズ可能にする
        serializable_results = []
        for r in result['results']:
            sr = r.copy()
            if 'gt_bbox' in sr and sr['gt_bbox'] is not None:
                sr['gt_bbox'] = list(sr['gt_bbox'])
            serializable_results.append(sr)
        
        json.dump({
            'map': result['map'],
            'avg_iou': result['avg_iou'],
            'total_samples': result['total_samples'],
            'valid_predictions': result['valid_predictions'],
            'key_found_rate': result['key_found_rate'],
            'value_found_rate': result['value_found_rate'],
            'quality_stats': result['quality_stats'],
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n結果を保存: {output_path}")


if __name__ == '__main__':
    main()
