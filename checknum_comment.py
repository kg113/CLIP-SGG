import pickle
data = pickle.load(open('evaluate/8/processed/dataset.pkl', 'rb'))
print(f"總樣本數: {len(data)}")
print(f"第一個樣本: {data[0][0]}")  # 圖像路徑
print(f"第二個樣本: {data[1][0]}")  # 圖像路徑

# 檢查是否有重複圖像（表示使用多個描述）
image_paths = [item[0] for item in data[:10]]
print(f"\n前 10 個樣本的圖像:")
for i, path in enumerate(image_paths):
    print(f"{i}: {path}")