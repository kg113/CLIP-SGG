# 1. 訓練 Baseline 2（完全保留原路徑）
python training.py -D 8 -B 64

# 2. 訓練 SGG（從頭訓練，權重會存於 weights/sgg/8_best.pt 與 8_final.pt）
python sgg/training.py -D 8 -B 64

# （可選）若想從 Baseline 2 權重熱啟動 SGG：
# python sgg/training.py -D 8 -B 64 --init-from-base 8_final.pt

# 3. 產生 Baseline 2 與 SGG 的推論結果（建議各輸出到獨立 CSV）
python predict.py -D 8 -C 8_final.pt -B 32 --use-pkl -O ./predic/out/csv/base_8.csv
python sgg/predict.py -D 8 -C 8_best.pt -B 32 --use-pkl -O ./predic/out/csv/sgg_8.csv

# 4. 直接產出 Baseline 2 vs SGG 的 ROUGE-L 對照表與 CIDEr 分數
python score/evaluate_rouge.py -C ./predic/out/csv/base_8.csv --compare ./predic/out/csv/sgg_8.csv
python score/evaluate_cider.py -C ./predic/out/csv/sgg_8.csv

# 5. 若之後補齊 Flickr30k 圖片，抽取 30k 場景圖只需執行：
python sgg/extract_sgg.py -D 30 -B 8