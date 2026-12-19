"""All-in-one Image Captioning Metric Evaluator (BLEU-1..4, METEOR, ROUGE-L, SPICE, CIDEr).

只需要修改下方的 CSV_FILES 路徑並直接執行即可：
    python score/evaluate_all.py
"""

# ============================================================================
# 使用者設定區：只要改這裡的 CSV 路徑就可以直接執行！
# ============================================================================
CSV_FILES = {
    "Base": "predic/out/csv/8kbase_no_train.csv",
    "TrainedBase": "predic/out/csv/8kfinal_train.csv",
    # "SGG Model": "predic/out/csv/sgg_8.csv",
}
CLEAN_CAPTIONS = False   # True 會在算分前先清理多餘空白與重複句號 (. . -> .)
TOP_N = 5                # 顯示 CIDEr 最高 / 最低的前 N 筆樣本
SAVE_OUTPUTS = True      # 是否將結果表與長條圖存進 score/results/
METEOR_BACKEND = "nltk"  # "nltk" (推薦：Windows/Linux 結果一致且不會卡死) 或 "auto" (先試 Java pycocoevalcap)
ENABLE_SPICE = True      # 是否計算 SPICE（需要 Java；第一次執行會自動從 Maven Central 下載 Stanford CoreNLP 約 377MB）
SPLIT = "unseen"         # "unseen" (推薦：val+test 共 1,295 張未見圖), "val" (1,051 張), "test" (244 張), "train", 或 "all"
DATASET_SIZE = "8"       # "8" (Flickr8k) 或 "30" (Flickr30k)，對應訓練時的切分順序
SPLIT_TRAIN_RATIO = 0.84 # 與 config.py / sgg/config.py 一致
SPLIT_VAL_RATIO = 0.13   # 與 config.py / sgg/config.py 一致
SPLIT_SEED = 100         # 與 config.py / sgg/config.py 一致
# ============================================================================

import argparse
import contextlib
import csv
import io
import os
import pickle
import re
import shutil
import subprocess
import sys
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from rouge_score import rouge_scorer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = (
    os.path.dirname(os.path.dirname(SCRIPT_DIR))
    if os.path.basename(SCRIPT_DIR) == "metrics"
    else os.path.dirname(SCRIPT_DIR)
)
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sgg.rerank import compute_chair_metrics

PRIMARY_METRIC_COLS = [
    "BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4",
    "METEOR", "ROUGE_L", "ROUGE_L_BestF1", "ROUGE_L_MeanF1", "SPICE", "CIDEr",
    "CHAIR_s", "CHAIR_i", "Obj_Recall",
]
SPICE_SUB_COLS = ["SPICE_Object", "SPICE_Relation", "SPICE_Attribute"]
VALID_SPLITS = ("unseen", "val", "test", "train", "all")

CORENLP_FILES = [
    (
        "stanford-corenlp-3.6.0.jar",
        "https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/stanford-corenlp-3.6.0.jar",
        1_000_000,
    ),
    (
        "stanford-corenlp-3.6.0-models.jar",
        "https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0/stanford-corenlp-3.6.0-models.jar",
        100_000_000,
    ),
]


def get_split_image_set(
    split: str,
    dataset_size: str = DATASET_SIZE,
    train_ratio: float = SPLIT_TRAIN_RATIO,
    val_ratio: float = SPLIT_VAL_RATIO,
    seed: int = SPLIT_SEED,
    fallback_images: Optional[List[str]] = None,
) -> Optional[Set[str]]:
    """Return allowed image basenames matching dataset.split_dataset_by_image, or None for 'all'."""
    if split not in VALID_SPLITS:
        raise ValueError(f"不支援的 split: {split!r}，請選擇 {VALID_SPLITS}")
    if split == "all":
        return None

    pkl_path = os.path.join(BASE_DIR, "evaluate", str(dataset_size), "processed", "dataset.pkl")
    cap_path = os.path.join(BASE_DIR, "evaluate", str(dataset_size), "captions.csv")

    if os.path.isfile(pkl_path):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        unique_imgs = list(dict.fromkeys(os.path.basename(str(item[0])) for item in data))
    elif os.path.isfile(cap_path):
        with open(cap_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            unique_imgs = list(
                dict.fromkeys(
                    os.path.basename(str(row.get("image") or row.get("img_save_path") or ""))
                    for row in reader
                    if (row.get("image") or row.get("img_save_path"))
                )
            )
    elif fallback_images:
        print(
            f"Warning: 找不到 {pkl_path} 與 {cap_path}，改用 CSV 內圖片順序做 split。",
            flush=True,
        )
        unique_imgs = list(dict.fromkeys(os.path.basename(str(p)) for p in fallback_images))
    else:
        raise FileNotFoundError(
            f"無法決定 split={split!r}：找不到 {pkl_path} 或 {cap_path}。"
            f"請確認 -D / DATASET_SIZE={dataset_size!r} 是否正確，或改用 --split all。"
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(unique_imgs)

    n_total = len(unique_imgs)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    split_map = {
        "train": set(unique_imgs[:n_train]),
        "val": set(unique_imgs[n_train:n_train + n_val]),
        "test": set(unique_imgs[n_train + n_val:]),
        "unseen": set(unique_imgs[n_train:]),
    }
    return split_map[split]


def resolve_csv_path(path_str: str) -> str:
    """Resolve CSV path relative to CWD, script directory, or basemodel/."""
    candidates = [
        path_str,
        os.path.join(SCRIPT_DIR, path_str),
        os.path.join(BASE_DIR, path_str),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError(
        f"找不到 CSV 檔案: {path_str}\n已檢查路徑:\n  - " + "\n  - ".join(os.path.abspath(c) for c in candidates)
    )


def clean_caption(text: str) -> str:
    """Normalize whitespace and duplicate punctuation artifacts."""
    text = (text or "").strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.!?])(\s*\1)+", r"\1", text)
    return text


def _get_references(row: Dict[str, str]) -> List[str]:
    keys = [f"targetcaption{i}" for i in range(1, 6)] + ["targetcaption"]
    refs = []
    for k in keys:
        val = row.get(k)
        if val and val.strip():
            refs.append(val.strip())
    return refs


def load_caption_csv(
    csv_path: str,
    clean: bool = False,
    allowed_images: Optional[Set[str]] = None,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, List[str]]]:
    """Load generated captions and reference captions from predict.py / evaluates.py CSV."""
    resolved = resolve_csv_path(csv_path)
    images: List[str] = []
    gts: Dict[str, List[str]] = {}
    res: Dict[str, List[str]] = {}
    skipped = 0

    with open(resolved, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_raw = row.get("img_save_path") or ""
            if allowed_images is not None and os.path.basename(img_raw) not in allowed_images:
                continue
            refs = _get_references(row)
            if not refs:
                skipped += 1
                continue
            gen = (row.get("caption") or "").strip()
            if clean:
                gen = clean_caption(gen)
            img_id = str(len(images))
            images.append(img_raw or f"sample_{img_id}")
            gts[img_id] = refs
            res[img_id] = [gen]

    if skipped > 0:
        print(f"Warning: {resolved} 有 {skipped} 筆缺少參考答案，已略過。")
    if not images:
        if allowed_images is not None:
            raise ValueError(
                f"套用 split 過濾後沒有符合的資料（allowed_images={len(allowed_images)}）: {resolved}。"
                "請檢查 --dataset (-D) 是否正確，或改用 --split all。"
            )
        raise ValueError(f"CSV 內沒有可評分資料: {resolved}")

    return images, gts, res


class _DeadMeteor:
    """Sentinel class to neutralize Meteor.__del__ after explicit cleanup."""

    def __del__(self):
        pass


def _safe_close_meteor(scorer) -> None:
    """Clean up a pycocoevalcap Meteor instance without deadlocking on self.lock."""
    if scorer is None:
        return
    lock = getattr(scorer, "lock", None)
    if lock is not None:
        try:
            if lock.locked():
                lock.release()
        except RuntimeError:
            pass
    proc = getattr(scorer, "meteor_p", None)
    if proc is not None:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
    scorer.__class__ = _DeadMeteor


def _compute_meteor(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]],
    backend: str = METEOR_BACKEND,
) -> Tuple[float, str]:
    """Compute METEOR via NLTK (default) or pycocoevalcap Java subprocess."""
    if backend in ("auto", "pycocoevalcap"):
        has_java = shutil.which("java")
        if has_java:
            scorer = None
            try:
                from pycocoevalcap.meteor.meteor import Meteor

                scorer = Meteor()
                with contextlib.redirect_stdout(io.StringIO()):
                    score, _ = scorer.compute_score(gts, res)
                return float(score), "pycocoevalcap"
            except Exception as exc:
                if backend == "pycocoevalcap":
                    raise
                print(f"Warning: pycocoevalcap METEOR failed ({exc}); falling back to NLTK.")
            finally:
                _safe_close_meteor(scorer)
        elif backend == "pycocoevalcap":
            raise RuntimeError("Java executable not found for pycocoevalcap METEOR backend.")

    import nltk
    from nltk.translate.meteor_score import meteor_score

    for corpus in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{corpus}")
        except LookupError:
            nltk.download(corpus, quiet=True)

    scores = []
    for img_id in gts:
        hyp_tokens = re.findall(r"\w+|[^\w\s]", res[img_id][0].lower())
        ref_tokens_list = [re.findall(r"\w+|[^\w\s]", ref.lower()) for ref in gts[img_id]]
        scores.append(meteor_score(ref_tokens_list, hyp_tokens))
    return float(np.mean(scores)), "nltk"


def _get_java_major_version() -> int:
    """Return installed Java major version (e.g., 8, 11, 17), or 0 if unavailable."""
    try:
        proc = subprocess.run(
            ["java", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (proc.stderr or "") + "\n" + (proc.stdout or "")
        match = re.search(r'version\s+"(\d+)(?:\.(\d+))?', out)
        if not match:
            return 0
        major = int(match.group(1))
        if major == 1 and match.group(2):
            return int(match.group(2))
        return major
    except Exception:
        return 0


def _ensure_stanford_corenlp() -> bool:
    """Download Stanford CoreNLP 3.6.0 JARs from Maven Central HTTPS if missing."""
    import pycocoevalcap.spice.spice as spice_mod

    lib_dir = os.path.join(os.path.dirname(os.path.abspath(spice_mod.__file__)), "lib")
    os.makedirs(lib_dir, exist_ok=True)

    for filename, url, min_bytes in CORENLP_FILES:
        target = os.path.join(lib_dir, filename)
        if os.path.isfile(target) and os.path.getsize(target) >= min_bytes:
            continue

        tmp_path = target + ".tmp"
        print(f"Downloading {filename} from Maven Central ...", flush=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                next_report = 25 * 1024 * 1024
                with open(tmp_path, "wb") as out_f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_report or (total and downloaded >= total):
                            if total:
                                pct = downloaded / total * 100.0
                                print(
                                    f"  {filename}: {downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.1f}%)",
                                    flush=True,
                                )
                            else:
                                print(f"  {filename}: {downloaded / (1024 * 1024):.1f} MB", flush=True)
                            next_report += 25 * 1024 * 1024
            if os.path.getsize(tmp_path) < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {os.path.getsize(tmp_path)} bytes")
            os.replace(tmp_path, target)
            print(f"Saved {filename} to {target}", flush=True)
        except Exception as exc:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            print(
                f"Warning: 無法下載 {filename} ({exc})。\n"
                f"若伺服器無法連外網，請從有網路的電腦下載以下兩個檔案並放到 {lib_dir} ：\n"
                f"  1) {CORENLP_FILES[0][1]}\n"
                f"  2) {CORENLP_FILES[1][1]}",
                flush=True,
            )
            return False

    return True


def _compute_spice(gts: Dict[str, List[str]], res: Dict[str, List[str]]) -> Tuple[float, Dict[str, float]]:
    """Compute SPICE (and Object/Relation/Attribute F-scores) via pycocoevalcap."""
    if not shutil.which("java"):
        print(
            "Warning: 未偵測到 Java，已略過 SPICE（SPICE=N/A）。"
            "若需本機計算 SPICE，可執行 `conda install -c conda-forge openjdk=11`。",
            flush=True,
        )
        return float("nan"), {}

    if not _ensure_stanford_corenlp():
        return float("nan"), {}

    from pycocoevalcap.spice.spice import Spice

    clean_gts = {k: [re.sub(r"[\r\n]+", " ", ref).strip() for ref in v] for k, v in gts.items()}
    clean_res = {k: [re.sub(r"[\r\n]+", " ", hyp).strip() for hyp in v] for k, v in res.items()}

    java_major = _get_java_major_version()
    old_jdk_opts = os.environ.get("JDK_JAVA_OPTIONS")
    add_opens_list = [
        "--add-opens=java.base/java.lang=ALL-UNNAMED",
        "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
        "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
        "--add-opens=java.base/java.util=ALL-UNNAMED",
        "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED",
        "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
        "--add-opens=java.base/java.math=ALL-UNNAMED",
        "--add-opens=java.base/java.io=ALL-UNNAMED",
        "--add-opens=java.base/java.net=ALL-UNNAMED",
        "--add-opens=java.base/java.nio=ALL-UNNAMED",
        "--add-opens=java.base/java.nio.charset=ALL-UNNAMED",
        "--add-opens=java.base/java.text=ALL-UNNAMED",
        "--add-opens=java.base/java.time=ALL-UNNAMED",
        "--add-opens=java.sql/java.sql=ALL-UNNAMED",
    ]
    if java_major >= 22:
        add_opens_list.append("--enable-native-access=ALL-UNNAMED")
    add_opens = " ".join(add_opens_list)
    if java_major >= 9:
        os.environ["JDK_JAVA_OPTIONS"] = f"{old_jdk_opts} {add_opens}".strip() if old_jdk_opts else add_opens

    try:
        # 不抑制 stdout，讓第一次執行自動下載 Stanford CoreNLP (~377MB) 的進度條可見
        scorer = Spice()
        avg_score, sample_scores = scorer.compute_score(clean_gts, clean_res)

        sub_scores: Dict[str, float] = {}
        for cat in ("Object", "Relation", "Attribute"):
            vals = [
                s[cat]["f"]
                for s in sample_scores
                if cat in s and isinstance(s[cat], dict) and "f" in s[cat]
            ]
            arr = np.asarray(vals, dtype=float)
            valid = arr[~np.isnan(arr)]
            sub_scores[f"SPICE_{cat}"] = float(np.mean(valid)) if valid.size > 0 else float("nan")

        return float(avg_score), sub_scores
    except Exception as exc:
        print(f"Warning: SPICE evaluation failed ({exc}); setting SPICE=NaN.", flush=True)
        return float("nan"), {}
    finally:
        if java_major >= 9:
            if old_jdk_opts is None:
                os.environ.pop("JDK_JAVA_OPTIONS", None)
            else:
                os.environ["JDK_JAVA_OPTIONS"] = old_jdk_opts


def evaluate_csv(
    csv_path: str,
    clean: bool = False,
    meteor_backend: str = METEOR_BACKEND,
    enable_spice: bool = ENABLE_SPICE,
    split: str = SPLIT,
    dataset_size: str = DATASET_SIZE,
    allowed_images: Optional[Set[str]] = None,
    label: str = "",
) -> Dict:
    """Compute BLEU-1..4, METEOR, ROUGE-L (COCO & Best/Mean F1), SPICE, and CIDEr on a CSV."""
    tag = f"[{label}] " if label else ""
    if allowed_images is None and split != "all":
        allowed_images = get_split_image_set(split, dataset_size=dataset_size)

    print(f"{tag}Loading CSV: {csv_path} (split={split}) ...", flush=True)
    images, gts, res = load_caption_csv(csv_path, clean=clean, allowed_images=allowed_images)

    print(f"{tag}Computing BLEU-1..4, ROUGE-L, CIDEr ({len(images)} samples) ...", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        bleu_scores, _ = Bleu(4).compute_score(gts, res)
        coco_rouge, _ = Rouge().compute_score(gts, res)
        cider_score, cider_list = Cider().compute_score(gts, res)

    print(f"{tag}Computing METEOR (backend={meteor_backend}) ...", flush=True)
    meteor_val, used_meteor_backend = _compute_meteor(gts, res, backend=meteor_backend)

    if enable_spice:
        print(f"{tag}Computing SPICE (Stanford CoreNLP scene graph) ...", flush=True)
        spice_val, spice_sub = _compute_spice(gts, res)
    else:
        spice_val, spice_sub = float("nan"), {}

    print(f"{tag}Computing CHAIR hallucination & object recall metrics ...", flush=True)
    chair = compute_chair_metrics(gts, res)

    print(f"{tag}Computing per-sample ROUGE-L F1 ...", flush=True)
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    best_f1s = []
    mean_f1s = []
    samples = []

    for idx, img_name in enumerate(images):
        img_id = str(idx)
        gen = res[img_id][0]
        refs = gts[img_id]
        r_scores = [rs.score(ref, gen)["rougeL"].fmeasure for ref in refs]
        best_idx = int(np.argmax(r_scores))
        best_f1 = float(r_scores[best_idx])
        mean_f1 = float(np.mean(r_scores))
        best_f1s.append(best_f1)
        mean_f1s.append(mean_f1)
        samples.append({
            "image": img_name,
            "generated": gen,
            "best_reference": refs[best_idx],
            "cider": float(cider_list[idx]),
            "rouge_l_f1": best_f1,
        })

    metrics = {
        "BLEU_1": float(bleu_scores[0]),
        "BLEU_2": float(bleu_scores[1]),
        "BLEU_3": float(bleu_scores[2]),
        "BLEU_4": float(bleu_scores[3]),
        "METEOR": float(meteor_val),
        "ROUGE_L": float(coco_rouge),
        "ROUGE_L_BestF1": float(np.mean(best_f1s)),
        "ROUGE_L_MeanF1": float(np.mean(mean_f1s)),
        "SPICE": float(spice_val),
        "CIDEr": float(cider_score),
        "CHAIR_s": float(chair["CHAIR_s"]),
        "CHAIR_i": float(chair["CHAIR_i"]),
        "Obj_Recall": float(chair["Obj_Recall"]),
        "SPICE_Object": float(spice_sub.get("SPICE_Object", float("nan"))),
        "SPICE_Relation": float(spice_sub.get("SPICE_Relation", float("nan"))),
        "SPICE_Attribute": float(spice_sub.get("SPICE_Attribute", float("nan"))),
        "Num_Samples": len(images),
        "Split": split,
        "METEOR_Backend": used_meteor_backend,
    }
    return {"metrics": metrics, "samples": samples}


def _load_csv_image_basenames(csv_path: str) -> List[str]:
    resolved = resolve_csv_path(csv_path)
    with open(resolved, "r", encoding="utf-8", newline="") as f:
        return [
            os.path.basename(r.get("img_save_path") or "")
            for r in csv.DictReader(f)
            if r.get("img_save_path")
        ]


def evaluate_many(
    csv_files: Dict[str, str],
    clean: bool = False,
    meteor_backend: str = METEOR_BACKEND,
    enable_spice: bool = ENABLE_SPICE,
    split: str = SPLIT,
    dataset_size: str = DATASET_SIZE,
) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """Evaluate one or multiple CSVs and return (summary_df, details_dict)."""
    if split == "all":
        allowed_images = None
        print(f"[Split=all] Dataset={dataset_size} | Evaluating all rows in CSV", flush=True)
    else:
        try:
            allowed_images = get_split_image_set(split, dataset_size=dataset_size)
        except FileNotFoundError:
            first_path = next(iter(csv_files.values()))
            fallback_imgs = _load_csv_image_basenames(first_path)
            allowed_images = get_split_image_set(
                split, dataset_size=dataset_size, fallback_images=fallback_imgs
            )
        print(
            f"[Split={split}] Dataset={dataset_size} | Allowed images={len(allowed_images)}",
            flush=True,
        )

    rows = []
    details = {}
    for name, path in csv_files.items():
        res = evaluate_csv(
            path,
            clean=clean,
            meteor_backend=meteor_backend,
            enable_spice=enable_spice,
            split=split,
            dataset_size=dataset_size,
            allowed_images=allowed_images,
            label=name,
        )
        details[name] = res
        row = {"Model": name, **res["metrics"]}
        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("Model")
    return summary_df, details


def print_summary_table(summary_df: pd.DataFrame):
    print("\n" + "=" * 108)
    split_title = ""
    if "Split" in summary_df.columns and summary_df["Split"].nunique() == 1:
        split_title = f" [split={summary_df['Split'].iloc[0]}]"
    print(f"IMAGE CAPTIONING METRICS SUMMARY{split_title}")
    print("=" * 108)
    display_df = summary_df.copy()

    # 若所有模型都沒有算 SPICE 子指標，隱藏這三欄保持終端表格整齊
    for sub_col in SPICE_SUB_COLS:
        if sub_col in display_df.columns and display_df[sub_col].isna().all():
            display_df = display_df.drop(columns=[sub_col])

    for col in PRIMARY_METRIC_COLS + SPICE_SUB_COLS:
        if col in display_df.columns:
            display_df[col] = display_df[col].map(lambda x: "N/A" if pd.isna(x) else f"{float(x):.4f}")
    print(display_df.to_string())

    if len(summary_df) >= 2:
        base_name = summary_df.index[0]
        print("\n" + "-" * 108)
        print(f"COMPARISON VS BASELINE ({base_name})")
        print("-" * 108)
        for model_name in summary_df.index[1:]:
            diffs = []
            for col in ["BLEU_1", "BLEU_4", "METEOR", "ROUGE_L", "SPICE", "CIDEr", "CHAIR_s", "CHAIR_i", "Obj_Recall"]:
                if col not in summary_df.columns:
                    continue
                b_raw = summary_df.loc[base_name, col]
                m_raw = summary_df.loc[model_name, col]
                if pd.isna(b_raw) or pd.isna(m_raw):
                    continue
                b_val = float(b_raw)
                m_val = float(m_raw)
                delta = m_val - b_val
                pct = (delta / b_val * 100.0) if abs(b_val) > 1e-12 else 0.0
                arrow = " (lower=better)" if col in ("CHAIR_s", "CHAIR_i") else ""
                diffs.append(f"{col}: {delta:+.4f} ({pct:+.1f}%){arrow}")
            print(f"  {model_name}: " + " | ".join(diffs))
    print("=" * 108)


def print_top_bottom_samples(name: str, samples: List[Dict], top_n: int = 5):
    if top_n <= 0 or not samples:
        return
    ranked = sorted(samples, key=lambda x: x["cider"], reverse=True)
    print(f"\n[{name}] Top {min(top_n, len(ranked))} Best (by CIDEr):")
    for i, s in enumerate(ranked[:top_n], 1):
        print(f"  {i}. {s['image']} | CIDEr={s['cider']:.4f} | ROUGE-L={s['rouge_l_f1']:.4f}")
        print(f"     Gen: {s['generated']}")
        print(f"     Ref: {s['best_reference']}")

    print(f"\n[{name}] Top {min(top_n, len(ranked))} Worst (by CIDEr):")
    for i, s in enumerate(ranked[-top_n:][::-1], 1):
        print(f"  {i}. {s['image']} | CIDEr={s['cider']:.4f} | ROUGE-L={s['rouge_l_f1']:.4f}")
        print(f"     Gen: {s['generated']}")
        print(f"     Ref: {s['best_reference']}")


MODEL_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]


def _get_model_colors(n: int) -> List[str]:
    return [MODEL_PALETTE[i % len(MODEL_PALETTE)] for i in range(max(1, n))]


def _short_model_label(name: str) -> str:
    preset = {
        "M0_Base": "M0\nBase",
        "M1_TrainedBase": "M1\nTrained",
        "M2_SGG_NodesOnly": "M2\nNodes",
        "M3_SGG_Full": "M3\nSGG",
        "M4_SGG_Patch": "M4\n+Patch",
        "M5_SCST": "M5\n+SCST",
        "M6_Full_Rerank": "M6\n+Rerank",
    }
    if name in preset:
        return preset[name]
    parts = [p[:12] for p in str(name).split("_") if p]
    if len(parts) >= 2:
        return f"{parts[0]}\n{parts[1]}"
    return str(name)[:12]


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def plot_metrics_bar(summary_df: pd.DataFrame, save_path: str = None, show: bool = False):
    """Plot [0,1] accuracy metrics (left), CIDEr (middle), and CHAIR hallucination (right)."""
    import matplotlib.pyplot as plt

    left_cols = ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "METEOR", "ROUGE_L", "ROUGE_L_BestF1"]
    left_labels = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "ROUGE-F1"]
    if "Obj_Recall" in summary_df.columns and not summary_df["Obj_Recall"].isna().all():
        left_cols.append("Obj_Recall")
        left_labels.append("ObjRec")
    if "SPICE" in summary_df.columns and not summary_df["SPICE"].isna().all():
        left_cols.append("SPICE")
        left_labels.append("SPICE")

    has_chair = (
        "CHAIR_s" in summary_df.columns
        and "CHAIR_i" in summary_df.columns
        and not summary_df["CHAIR_s"].isna().all()
    )

    models = list(summary_df.index)
    n_models = len(models)
    colors = _get_model_colors(n_models)
    rotate_vals = n_models >= 4
    val_rot = 90 if rotate_vals else 0

    if has_chair:
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(20.5, 6.2),
            gridspec_kw={"width_ratios": [3.6, 1.45, 1.45], "wspace": 0.22},
        )
    else:
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(16.5, 6.0),
            gridspec_kw={"width_ratios": [3.4, 1.35], "wspace": 0.20},
        )

    # Panel 1: Accuracy metrics [0, 1]
    x = np.arange(len(left_cols))
    width = 0.80 / max(1, n_models)
    legend_handles = []
    for m_idx, model_name in enumerate(models):
        raw_vals = [summary_df.loc[model_name, c] for c in left_cols]
        vals = [0.0 if pd.isna(v) else float(v) for v in raw_vals]
        offset = (m_idx - (n_models - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset, vals, width=width, color=colors[m_idx],
            edgecolor="white", linewidth=0.5, label=model_name, zorder=3,
        )
        legend_handles.append(bars[0])
        for bar, raw_v, v in zip(bars, raw_vals, vals):
            lbl = "N/A" if pd.isna(raw_v) else f"{v:.3f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.015,
                lbl,
                ha="center", va="bottom",
                rotation=val_rot, fontsize=7.5, color="#222222",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(left_labels, fontsize=9.5)
    valid_left_max = pd.to_numeric(summary_df[left_cols].stack(), errors="coerce").max()
    max_left = max(float(valid_left_max) if not pd.isna(valid_left_max) else 0.1, 0.1)
    ax1.set_ylim(0, min(1.08, max_left * (1.30 if rotate_vals else 1.22)))
    ax1.set_ylabel("Score", fontsize=10)
    title_suffix = " / SPICE" if "SPICE" in left_cols else ""
    ax1.set_title(f"N-gram / ROUGE / METEOR{title_suffix} (Higher is Better)", fontsize=11, fontweight="bold", pad=10)
    _style_axis(ax1)

    # Panel 2: CIDEr (matching unified model colors)
    x2 = np.arange(n_models)
    cider_raw = [summary_df.loc[m, "CIDEr"] for m in models]
    cider_vals = [0.0 if pd.isna(v) else float(v) for v in cider_raw]
    valid_ciders = [v for r, v in zip(cider_raw, cider_vals) if not pd.isna(r)]
    best_cider = max(valid_ciders) if valid_ciders else None

    bars2 = ax2.bar(
        x2, cider_vals, width=0.62, color=colors,
        edgecolor="white", linewidth=0.6, zorder=3,
    )
    max_cider = max(cider_vals + [0.01])

    # Subtle dotted reference line at M1 baseline if present
    m1_match = next((m for m in models if str(m).startswith("M1")), None)
    if m1_match is not None and not pd.isna(summary_df.loc[m1_match, "CIDEr"]):
        m1_val = float(summary_df.loc[m1_match, "CIDEr"])
        ax2.axhline(m1_val, linestyle=":", color="#666666", alpha=0.65, linewidth=1.2, zorder=2)

    for bar, raw_v, v in zip(bars2, cider_raw, cider_vals):
        lbl = "N/A" if pd.isna(raw_v) else f"{v:.3f}"
        is_best = (best_cider is not None and not pd.isna(raw_v) and abs(v - best_cider) < 1e-12)
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(0.012, max_cider * 0.02),
            lbl,
            ha="center", va="bottom",
            fontsize=8.5, fontweight=("bold" if is_best else "normal"),
            color=("#111111" if is_best else "#222222"),
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([_short_model_label(m) for m in models], rotation=0, fontsize=8.5)
    ax2.set_ylim(0, max(0.2, max_cider * 1.22))
    ax2.set_ylabel("Score", fontsize=10)
    ax2.set_title("CIDEr (Higher is Better)", fontsize=11, fontweight="bold", pad=10)
    _style_axis(ax2)

    # Panel 3: Hallucination Rate (%) — Lower is Better
    if has_chair:
        chair_cols = ["CHAIR_s", "CHAIR_i"]
        x3 = np.arange(len(chair_cols))
        width3 = 0.80 / max(1, n_models)
        best_chair = {}
        for c in chair_cols:
            vals_c = pd.to_numeric(summary_df[c], errors="coerce").dropna()
            best_chair[c] = float(vals_c.min()) * 100.0 if len(vals_c) > 0 else None

        max_chair_pct = 10.0
        for m_idx, model_name in enumerate(models):
            raw_vals = [summary_df.loc[model_name, c] for c in chair_cols]
            vals_pct = [0.0 if pd.isna(v) else float(v) * 100.0 for v in raw_vals]
            max_chair_pct = max(max_chair_pct, max(vals_pct))
            offset = (m_idx - (n_models - 1) / 2.0) * width3
            bars3 = ax3.bar(
                x3 + offset, vals_pct, width=width3, color=colors[m_idx],
                edgecolor="white", linewidth=0.5, zorder=3,
            )
            for c, bar, raw_v, vp in zip(chair_cols, bars3, raw_vals, vals_pct):
                lbl = "N/A" if pd.isna(raw_v) else f"{vp:.1f}%"
                is_best = (
                    best_chair[c] is not None
                    and not pd.isna(raw_v)
                    and abs(vp - best_chair[c]) < 1e-9
                )
                ax3.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max(0.8, max_chair_pct * 0.015),
                    lbl,
                    ha="center", va="bottom",
                    rotation=val_rot, fontsize=7.8,
                    fontweight=("bold" if is_best else "normal"),
                    color=("#111111" if is_best else "#222222"),
                )
        ax3.set_xticks(x3)
        ax3.set_xticklabels(["CHAIR_s", "CHAIR_i"], fontsize=10)
        ax3.set_ylim(0, max_chair_pct * (1.34 if rotate_vals else 1.24))
        ax3.set_ylabel("Rate (%)", fontsize=10)
        ax3.set_title("Hallucination Rate (Lower is Better)", fontsize=11, fontweight="bold", pad=10)
        _style_axis(ax3)

    if n_models > 1:
        fig.legend(
            legend_handles, models,
            loc="upper center", bbox_to_anchor=(0.5, 0.99),
            ncol=min(n_models, 7), frameon=True, fancybox=True,
            framealpha=0.95, edgecolor="#CCCCCC", fontsize=9.5,
        )

    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.045, right=0.985)
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
        print(f"\nSaved chart to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_pareto_tradeoff(summary_df: pd.DataFrame, save_path: str = None, show: bool = False):
    """Plot CIDEr (Y, higher=better) vs CHAIR_s % (X, lower=better) with non-overlapping callouts."""
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox

    if (
        len(summary_df) < 2
        or "CIDEr" not in summary_df.columns
        or "CHAIR_s" not in summary_df.columns
    ):
        return

    df_valid = summary_df.dropna(subset=["CIDEr", "CHAIR_s"])
    if len(df_valid) < 2:
        return

    models = list(summary_df.index)
    all_colors = _get_model_colors(len(models))
    color_map = {m: all_colors[i] for i, m in enumerate(models)}

    pts_models = list(df_valid.index)
    xs = df_valid["CHAIR_s"].astype(float).values * 100.0
    ys = df_valid["CIDEr"].astype(float).values

    best_cider_idx = int(np.argmax(ys))
    best_chair_idx = int(np.argmin(xs))

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Progression path and directional mid-segment arrows
    ax.plot(xs, ys, linestyle="--", color="#888888", alpha=0.60, linewidth=1.35, zorder=2)
    for i in range(len(xs) - 1):
        dx, dy = xs[i + 1] - xs[i], ys[i + 1] - ys[i]
        if np.hypot(dx, dy) > 1e-3:
            mx = xs[i] + 0.55 * dx
            my = ys[i] + 0.55 * dy
            ax.annotate(
                "",
                xy=(mx + 0.08 * dx, my + 0.08 * dy),
                xytext=(mx - 0.08 * dx, my - 0.08 * dy),
                arrowprops=dict(arrowstyle="->", color="#777777", lw=1.2, alpha=0.75),
                zorder=2,
            )

    # Scatter points
    for idx, (m_name, x_val, y_val) in enumerate(zip(pts_models, xs, ys)):
        is_special = (idx == best_cider_idx or idx == best_chair_idx)
        ax.scatter(
            x_val, y_val,
            s=(185 if is_special else 140),
            color=color_map[m_name],
            edgecolors=("#111111" if is_special else "#222222"),
            linewidths=(1.5 if is_special else 1.0),
            zorder=4,
        )

    # Axis limits with generous padding for callouts
    x_span = max(float(xs.max() - xs.min()), 5.0)
    y_span = max(float(ys.max() - ys.min()), 0.08)
    ax.set_xlim(float(xs.min()) - x_span * 0.34, float(xs.max()) + x_span * 0.28)
    ax.set_ylim(float(ys.min()) - y_span * 0.26, float(ys.max()) + y_span * 0.28)

    ax.set_xlabel("Sentence Hallucination Rate CHAIR_s (%)  —  Lower is Better", fontsize=10.5, labelpad=8)
    ax.set_ylabel("CIDEr Score  —  Higher is Better", fontsize=10.5, labelpad=8)

    title = "Accuracy vs. Faithfulness Trade-off"
    split_val = summary_df["Split"].iloc[0] if "Split" in summary_df.columns else None
    n_val = summary_df["Num_Samples"].iloc[0] if "Num_Samples" in summary_df.columns else None
    meta_parts = []
    if split_val is not None and not pd.isna(split_val):
        meta_parts.append(f"split={split_val}")
    if n_val is not None and not pd.isna(n_val):
        meta_parts.append(f"N={int(n_val)}")
    if meta_parts:
        title += f" ({', '.join(meta_parts)})"
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)

    # Directional cue badge in top-left corner
    badge_text = ax.text(
        0.025, 0.96,
        "← Ideal Direction\n(Lower Hallucination, Higher CIDEr)",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=8.5, color="#1B5E20", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#E8F5E9", edgecolor="#66BB6A", alpha=0.92),
        zorder=5,
    )

    # Force initial render to obtain exact pixel bounding boxes for collision-free labels
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)
    placed_boxes = [badge_text.get_window_extent(renderer=renderer).expanded(1.06, 1.12)]

    # Reserve small boxes around every scatter marker and line midpoints so callouts stay clear
    pt_boxes = []
    for x_val, y_val in zip(xs, ys):
        px, py = ax.transData.transform((x_val, y_val))
        pt_boxes.append(Bbox.from_extents(px - 12, py - 12, px + 12, py + 12))
    seg_pts = []
    for i in range(len(xs) - 1):
        for frac in (0.25, 0.5, 0.75):
            sx = xs[i] + frac * (xs[i + 1] - xs[i])
            sy = ys[i] + frac * (ys[i + 1] - ys[i])
            seg_pts.append(ax.transData.transform((sx, sy)))

    candidate_offsets = [
        (0, 26), (0, -34), (-62, 18), (62, 18),
        (-62, -26), (62, -26), (-95, 0), (95, 0),
        (30, -38), (-30, -38), (30, 32), (-30, 32),
        (-85, 42), (85, 42), (-85, -52), (85, -52),
        (0, 56), (0, -64), (-115, 28), (115, 28),
        (-115, -36), (115, -36), (-125, 62), (125, 62),
        (-125, -68), (125, -68), (0, 86), (0, -90),
    ]

    # Place dense points starting from outer edges for cleaner fan-out
    for idx, (m_name, x_val, y_val) in enumerate(zip(pts_models, xs, ys)):
        tag = ""
        if idx == best_cider_idx and idx == best_chair_idx:
            tag = " [Best]"
        elif idx == best_cider_idx:
            tag = " [Best CIDEr]"
        elif idx == best_chair_idx:
            tag = " [Lowest CHAIR_s]"
        label_str = f"{m_name}{tag}\n(CIDEr {y_val:.3f}, CHAIR_s {x_val:.1f}%)"

        best_ann = None
        best_cost = float("inf")
        best_box = None
        for ox, oy in candidate_offsets:
            ann = ax.annotate(
                label_str,
                xy=(x_val, y_val),
                xytext=(ox, oy),
                textcoords="offset points",
                ha="center", va="center",
                fontsize=7.8, color="#1F1F1F",
                bbox=dict(
                    boxstyle="round,pad=0.30",
                    facecolor="white",
                    edgecolor=color_map[m_name],
                    linewidth=1.0,
                    alpha=0.94,
                ),
                arrowprops=dict(
                    arrowstyle="-", color="#666666", lw=0.85,
                    shrinkA=2, shrinkB=6, alpha=0.8,
                ),
                zorder=6,
            )
            fig.canvas.draw()
            bb = ann.get_window_extent(renderer=renderer).expanded(1.06, 1.12)

            cost = 0.0
            # Penalize leaving the axes frame heavily (keep generous margin from spines)
            if bb.x0 < ax_bbox.x0 + 10:
                cost += (ax_bbox.x0 + 10 - bb.x0) * 120.0
            if bb.x1 > ax_bbox.x1 - 10:
                cost += (bb.x1 - (ax_bbox.x1 - 10)) * 120.0
            if bb.y0 < ax_bbox.y0 + 10:
                cost += (ax_bbox.y0 + 10 - bb.y0) * 120.0
            if bb.y1 > ax_bbox.y1 - 10:
                cost += (bb.y1 - (ax_bbox.y1 - 10)) * 120.0

            # Penalize overlapping already-placed callouts / badge
            for pb in placed_boxes:
                if bb.overlaps(pb):
                    iw = min(bb.x1, pb.x1) - max(bb.x0, pb.x0)
                    ih = min(bb.y1, pb.y1) - max(bb.y0, pb.y0)
                    cost += 2000.0 + max(0.0, iw) * max(0.0, ih) * 2.0

            # Penalize covering any scatter marker
            for mb in pt_boxes:
                if bb.overlaps(mb):
                    iw = min(bb.x1, mb.x1) - max(bb.x0, mb.x0)
                    ih = min(bb.y1, mb.y1) - max(bb.y0, mb.y0)
                    cost += 1200.0 + max(0.0, iw) * max(0.0, ih) * 1.5

            # Gently discourage covering dashed progression segments
            for sx, sy in seg_pts:
                if bb.x0 <= sx <= bb.x1 and bb.y0 <= sy <= bb.y1:
                    cost += 220.0

            # Prefer shorter offsets as tie-breaker
            cost += np.hypot(ox, oy) * 0.25

            if cost < best_cost:
                best_cost = cost
                if best_ann is not None:
                    best_ann.remove()
                best_ann = ann
                best_box = bb
                if cost < 30.0:
                    break
            else:
                ann.remove()

        if best_box is not None:
            placed_boxes.append(best_box)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.16)
        print(f"Saved Pareto chart to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def run_evaluation(
    csv_files: Dict[str, str],
    clean: bool = False,
    top_n: int = 5,
    save_outputs: bool = True,
    show_plot: bool = False,
    meteor_backend: str = METEOR_BACKEND,
    enable_spice: bool = ENABLE_SPICE,
    split: str = SPLIT,
    dataset_size: str = DATASET_SIZE,
):
    summary_df, details = evaluate_many(
        csv_files,
        clean=clean,
        meteor_backend=meteor_backend,
        enable_spice=enable_spice,
        split=split,
        dataset_size=dataset_size,
    )
    print_summary_table(summary_df)

    for name, info in details.items():
        print_top_bottom_samples(name, info["samples"], top_n=top_n)

    if save_outputs:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        summary_csv = os.path.join(RESULTS_DIR, f"metrics_summary_{split}.csv")
        summary_df.to_csv(summary_csv, encoding="utf-8-sig")
        print(f"\nSaved summary table to: {summary_csv}")
        chart_path = os.path.join(RESULTS_DIR, f"metrics_comparison_{split}.png")
        pareto_path = os.path.join(RESULTS_DIR, f"metrics_pareto_{split}.png")
    else:
        chart_path = None
        pareto_path = None

    plot_metrics_bar(summary_df, save_path=chart_path, show=show_plot)
    plot_pareto_tradeoff(summary_df, save_path=pareto_path, show=show_plot)
    return summary_df, details


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate BLEU-1..4, METEOR, ROUGE-L, SPICE, and CIDEr from CSV.")
    parser.add_argument("-C", "--csv", nargs="+", default=None, help="One or more CSV paths (overrides CSV_FILES)")
    parser.add_argument("--names", nargs="+", default=None, help="Display names corresponding to --csv")
    parser.add_argument(
        "--split",
        choices=list(VALID_SPLITS),
        default=None,
        help="Dataset split to evaluate (default: SPLIT in script; 'unseen' = val+test)",
    )
    parser.add_argument(
        "-D", "--dataset",
        choices=["8", "30"],
        default=None,
        help="Dataset size for canonical split ordering (default: DATASET_SIZE in script)",
    )
    parser.add_argument("--clean", action="store_true", help="Normalize generated captions before scoring")
    parser.add_argument("-N", "--top-n", type=int, default=TOP_N, help="Show top/bottom N samples")
    parser.add_argument(
        "--meteor-backend",
        choices=["nltk", "auto", "pycocoevalcap"],
        default=None,
        help="METEOR backend (default: METEOR_BACKEND in script)",
    )
    parser.add_argument("--no-spice", action="store_true", help="Skip SPICE metric (faster / no Java required)")
    parser.add_argument("--no-save", action="store_true", help="Do not save results into score/results/")
    parser.add_argument(
        "--from-summary",
        type=str,
        default=None,
        help="Re-render comparison and Pareto charts directly from an existing metrics_summary_*.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for charts when using --from-summary (default: same folder as summary CSV)",
    )
    parser.add_argument("--bar-out", type=str, default=None, help="Exact output path for bar chart PNG (--from-summary)")
    parser.add_argument("--pareto-out", type=str, default=None, help="Exact output path for Pareto PNG (--from-summary)")
    return parser


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    args = build_parser().parse_args()
    if args.from_summary:
        summary_path = os.path.abspath(args.from_summary)
        summary_df = pd.read_csv(summary_path, index_col=0)
        split_label = str(summary_df["Split"].iloc[0]) if "Split" in summary_df.columns and len(summary_df) > 0 else "custom"
        out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.dirname(summary_path)
        bar_path = os.path.abspath(args.bar_out) if args.bar_out else os.path.join(out_dir, f"metrics_comparison_{split_label}.png")
        pareto_path = os.path.abspath(args.pareto_out) if args.pareto_out else os.path.join(out_dir, f"metrics_pareto_{split_label}.png")
        plot_metrics_bar(summary_df, save_path=bar_path, show=False)
        plot_pareto_tradeoff(summary_df, save_path=pareto_path, show=False)
        sys.exit(0)

    if args.csv:
        if args.names and len(args.names) == len(args.csv):
            target_files = dict(zip(args.names, args.csv))
        else:
            target_files = {os.path.splitext(os.path.basename(p))[0]: p for p in args.csv}
    else:
        target_files = CSV_FILES

    run_evaluation(
        csv_files=target_files,
        clean=(args.clean or CLEAN_CAPTIONS),
        top_n=args.top_n,
        save_outputs=(SAVE_OUTPUTS and not args.no_save),
        show_plot=False,
        meteor_backend=(args.meteor_backend or METEOR_BACKEND),
        enable_spice=(ENABLE_SPICE and not args.no_spice),
        split=(args.split or SPLIT),
        dataset_size=(args.dataset or DATASET_SIZE),
    )
