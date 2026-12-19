"""
重新生成數據集：使用 last_hidden_state 而非 pooler_output
"""

import os
import pickle
from tqdm import tqdm
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

def regenerate_dataset_with_patches(
    dataset_type='30',  # '30' for 30k, '8' for 8k
    clip_model_name='openai/clip-vit-large-patch14'
):
    """
    從原始數據集重新提取 CLIP patch embeddings
    """
    
    # 根據 dataset_type 設定路徑
    dataset_path = f'evaluate/{dataset_type}'
    original_dataset_path = f'{dataset_path}/processed/dataset.pkl'
    output_path = f'{dataset_path}/processed/dataset_patches.pkl'
    
    # 載入原始數據集
    print(f"載入原始數據集: {original_dataset_path}")
    with open(original_dataset_path, 'rb') as f:
        original_data = pickle.load(f)
    
    print(f"原始數據集大小: {len(original_data)} 個樣本")
    
    # 檢查第一個樣本的格式
    sample = original_data[0]
    print(f"樣本格式: {len(sample)} 個元素")
    print(f"  - 元素 0 (路徑): {type(sample[0])}")
    print(f"  - 元素 1 (嵌入): {type(sample[1])} 形狀 {len(sample[1]) if hasattr(sample[1], '__len__') else 'N/A'}")
    print(f"  - 元素 2 (描述): {type(sample[2])}")
    
    # 載入 CLIP 模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n載入 CLIP 模型到 {device}...")
    processor = CLIPProcessor.from_pretrained(clip_model_name)
    model = CLIPModel.from_pretrained(clip_model_name).vision_model.to(device)
    model.eval()
    
    # 假設圖像儲存路徑
    image_base_paths = [
        f'{dataset_path}/img',
        'evaluate/img',
        'data/flickr30k/images',
        'data/images',
        'images'
    ]
    
    # 找到實際圖像路徑
    image_base = None
    for path in image_base_paths:
        if os.path.exists(path):
            image_base = path
            break
    
    if image_base is None:
        print("❌ 找不到圖像目錄！請指定圖像路徑。")
        print("嘗試的路徑：", image_base_paths)
        return
    
    print(f"圖像目錄: {image_base}")
    
    # 重新處理所有樣本
    new_data = []
    errors = 0
    
    print("\n開始重新提取特徵...")
    for idx, (img_path, old_emb, caption) in enumerate(tqdm(original_data)):
        try:
            # 構建完整圖像路徑
            full_path = os.path.join(image_base, img_path)
            
            if not os.path.exists(full_path):
                # 如果直接路徑不存在，嘗試只用文件名
                full_path = os.path.join(image_base, os.path.basename(img_path))
            
            if not os.path.exists(full_path):
                raise FileNotFoundError(f"找不到圖像: {img_path}")
            
            # 載入並處理圖像
            image = Image.open(full_path).convert('RGB')
            inputs = processor(images=image, return_tensors='pt').to(device)
            
            # 提取 last_hidden_state
            with torch.no_grad():
                outputs = model(**inputs)
                patch_embeddings = outputs.last_hidden_state  # [1, 257, 1024]
                patch_embeddings = patch_embeddings.squeeze(0).cpu().numpy()  # [257, 1024]
            
            new_data.append((img_path, patch_embeddings, caption))
            
        except Exception as e:
            errors += 1
            if errors <= 5:  # 只顯示前 5 個錯誤
                print(f"\n錯誤處理 {img_path}: {e}")
    
    print(f"\n處理完成！")
    print(f"  - 成功: {len(new_data)} 個樣本")
    print(f"  - 失敗: {errors} 個樣本")
    
    if len(new_data) == 0:
        print("❌ 沒有成功處理任何樣本！")
        return
    
    # 儲存新數據集
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(new_data, f)
    
    print(f"\n✅ 新數據集已儲存: {output_path}")
    
    # 驗證
    print("\n驗證新數據集...")
    with open(output_path, 'rb') as f:
        verify_data = pickle.load(f)
    
    sample = verify_data[0]
    print(f"新樣本格式:")
    print(f"  - 路徑: {sample[0]}")
    print(f"  - 嵌入形狀: {sample[1].shape}")  # 應該是 (257, 1024)
    print(f"  - 描述: {sample[2][:50]}...")
    
    return output_path

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='重新生成數據集')
    parser.add_argument(
        '-D',
        '--dataset',
        type=str,
        default='30',
        choices=['30', '8'],
        help='Dataset to use: 30 (30k) or 8 (8k)'
    )
    args = parser.parse_args()
    
    regenerate_dataset_with_patches(dataset_type=args.dataset)
