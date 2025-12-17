import os
import numpy as np
from PIL import Image

# --- 配置 ---
INPUT_DIR = 'output_maps'      # 刚才生成的图片文件夹
OUTPUT_DIR = 'cleaned_tiles'   # 清洗后的结果存这里
THRESHOLD = 127                # 亮度阈值：大于这个算墙，小于算路

# 定义颜色 (R, G, B)
COLOR_WALL = (255, 255, 255)   # 白墙
COLOR_FLOOR = (0, 0, 0)        # 黑路
COLOR_CHEST = (0, 0, 255)      # 蓝宝箱
COLOR_SAFE = (0, 255, 0)       # 绿安全屋

def clean_image(image_path, save_path):
    # 1. 打开图片
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    
    # 2. 创建一个空的新画布
    new_arr = np.zeros_like(arr)
    
    rows, cols, _ = arr.shape
    
    # 3. 逐个像素扫描
    for r in range(rows):
        for c in range(cols):
            pixel = arr[r, c]
            r_val, g_val, b_val = pixel
            
            # --- 逻辑 A: 识别特殊颜色 (宝箱/安全屋) ---
            # 如果蓝色分量很强，且红绿很弱 -> 判定为宝箱
            if b_val > 150 and r_val < 100 and g_val < 100:
                new_arr[r, c] = COLOR_CHEST
            
            # 如果绿色分量很强 -> 判定为安全屋
            elif g_val > 150 and r_val < 100 and b_val < 100:
                new_arr[r, c] = COLOR_SAFE
            
            # --- 逻辑 B: 剩下的非黑即白 ---
            else:
                # 计算亮度
                brightness = (int(r_val) + int(g_val) + int(b_val)) / 3
                
                if brightness > THRESHOLD:
                    new_arr[r, c] = COLOR_WALL  # 墙
                else:
                    new_arr[r, c] = COLOR_FLOOR # 路

    # 4. 保存清洗后的图片
    cleaned_img = Image.fromarray(new_arr)
    # 稍微放大一点 (256x256)，方便你肉眼挑选，不用盯着小图看
    cleaned_img = cleaned_img.resize((256, 256), resample=Image.NEAREST)
    cleaned_img.save(save_path)
    print(f"清洗完毕: {save_path}")

def main():
    # 如果输出文件夹不存在，就创建一个
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # 获取 input 文件夹里的所有图片
    if not os.path.exists(INPUT_DIR):
        print(f"错误：找不到 {INPUT_DIR} 文件夹！")
        return

    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.png')]
    print(f"找到 {len(files)} 张图片，开始清洗...")
    
    for f in files:
        in_path = os.path.join(INPUT_DIR, f)
        out_path = os.path.join(OUTPUT_DIR, f)
        clean_image(in_path, out_path)
        
    print("-" * 30)
    print(f"全部搞定！请去 {OUTPUT_DIR} 文件夹里挑选你满意的积木吧！")

if __name__ == '__main__':
    main()