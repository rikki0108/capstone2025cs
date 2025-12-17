# 文件名：identify_special_tiles.py

import cv2
import os
import numpy as np

# ================= 配置区域 =================
WFC_TILES_DIR = "wfc_output" # 确保这是你包含 9433 张 tile_ID.png 的文件夹
TILE_SIZE = 64
# ============================================

def identify_colored_tiles(tiles_dir):
    special_ids = set()
    i = 0
    
    print(f"--- 正在扫描 {tiles_dir} 中的 {TILE_SIZE}x{TILE_SIZE} Tile... ---")
    
    while True:
        path = os.path.join(tiles_dir, f"tile_{i}.png")
        if not os.path.exists(path):
            break
        
        img_color = cv2.imread(path, cv2.IMREAD_COLOR)
        
        if img_color is None:
            i += 1
            continue
        
        # 转换为 HSV 颜色空间
        hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
        
        # 绿色和蓝色范围
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([85, 255, 255])
        lower_blue = np.array([90, 50, 50])
        upper_blue = np.array([130, 255, 255])
        
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # 如果 Tile 中包含任何绿色或蓝色像素点
        if np.any(mask_green) or np.any(mask_blue):
            special_ids.add(i)
            
        i += 1

    return special_ids

if __name__ == "__main__":
    
    protected_tiles = identify_colored_tiles(WFC_TILES_DIR)
    
    if protected_tiles:
        print("\n=======================================================")
        print(f"✅ 成功识别到 {len(protected_tiles)} 个特殊 Tile ID：")
        print(protected_tiles)
        print("=======================================================")
        print("\n请将这些 ID 复制并粘贴到 WFC 修复脚本 (wfc_repair_full.py) 的 PROTECTED_TILES 集合中！")
    else:
        print("\n⚠️ 警告：未在 Tile 集中识别到绿色或蓝色特殊 Tile。")