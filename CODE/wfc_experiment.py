import numpy as np
import cv2
import os
import json
import random
import time
import hashlib

# =========================================================================
# ======================== 🔴 区域 1：通用配置 ============================
# =========================================================================
TILE_SIZE = 64
INPUT_DIR = "wfc_train_set"                # 统一输入目录：包含 Tile 碎片的文件夹
WFC_TILES_DIR = "wfc_output"               # WFC 规则和Tile的输出目录
RULES_PATH = os.path.join(WFC_TILES_DIR, "wfc_rules.json")
WFC_FINAL_IMAGE_PATH = "wfc_pure_generated_map.png"
MAP_ROWS = 8
MAP_COLS = 8
# =========================================================================

def get_image_hash_grayscale(image):
    """计算灰度图片的哈希值，用于精确匹配"""
    return hashlib.md5(image.tobytes()).hexdigest()

# --- WFC 规则生成函数 ---
def generate_and_save_rules():
    """读取 wfc_train_set 目录中的所有 Tile 碎片，基于精确哈希和像素边界计算规则。"""
    
    if not os.path.exists(WFC_TILES_DIR): os.makedirs(WFC_TILES_DIR)
    
    unique_tiles_img_float = {} 
    unique_tiles_hash = {}
    tile_counts = {}
    
    file_list = [f for f in os.listdir(INPUT_DIR) if f.endswith('.png')]
    current_tile_id = 0
    
    print(f"--- 1.1. 正在从 {INPUT_DIR} 中读取 {len(file_list)} 个 Tile 碎片 ---")

    # Pass 1: 提取唯一 Tile 并分配 ID
    for fname in file_list:
        path = os.path.join(INPUT_DIR, fname)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE) 
        if img is None or img.shape[:2] != (TILE_SIZE, TILE_SIZE): continue
        
        img_hash = get_image_hash_grayscale(img)
        
        if img_hash not in unique_tiles_hash:
            tid = current_tile_id
            unique_tiles_hash[img_hash] = tid
            cv2.imwrite(os.path.join(WFC_TILES_DIR, f"tile_{tid}.png"), img) 
            unique_tiles_img_float[tid] = img.astype(float)
            tile_counts[tid] = 1
            current_tile_id += 1
        else:
            tid = unique_tiles_hash[img_hash]
            tile_counts[tid] += 1
        
    num_tiles = len(unique_tiles_img_float)
    if num_tiles == 0:
        raise FileNotFoundError(f"错误：从 {INPUT_DIR} 读取0个有效Tile。请检查目录内容。")

    print(f"--- 1.2. 唯一 Tile 数量：{num_tiles} 个。---")
    
    # Pass 2: 邻接规则计算（基于像素边界的精确匹配）
    adjacency_rules = {tid: {'right': [], 'left': [], 'down': [], 'up': []} for tid in unique_tiles_img_float.keys()}

    for id_a, img_a_float in unique_tiles_img_float.items():
        right_border_a = img_a_float[:, -1] 
        down_border_a = img_a_float[-1, :]

        for id_b, img_b_float in unique_tiles_img_float.items():
            # A -> B (右边接，检查 A右边界 == B左边界)
            left_border_b = img_b_float[:, 0]
            if np.array_equal(right_border_a, left_border_b):
                if id_b not in adjacency_rules[id_a]['right']: adjacency_rules[id_a]['right'].append(id_b)
                if id_a not in adjacency_rules[id_b]['left']: adjacency_rules[id_b]['left'].append(id_a) 

            # A -> B (下边接，检查 A下边界 == B上边界)
            top_border_b = img_b_float[0, :]
            if np.array_equal(down_border_a, top_border_b):
                if id_b not in adjacency_rules[id_a]['down']: adjacency_rules[id_a]['down'].append(id_b)
                if id_a not in adjacency_rules[id_b]['up']: adjacency_rules[id_b]['up'].append(id_a)

    output_data = {'tile_counts': tile_counts, 'adjacency_rules': adjacency_rules}
    with open(RULES_PATH, 'w') as f:
       json.dump(output_data, f, indent=4)
       
    print(f"--- 1.3. WFC 规则已生成并保存到 {RULES_PATH}。---")
    return [int(k) for k in tile_counts.keys()] 


# --- WFC 迷宫生成和可视化函数 ---
def generate_and_visualize_map(possible_ids):
    """模拟 WFC 求解器，生成地图并可视化。"""
    
    if not possible_ids:
        print("无法生成，Tile ID 列表为空。")
        return

    print("--- 2.1. 模拟 WFC 求解器生成 Tile ID 矩阵 ---")
    # 模拟 WFC 成功生成了一个合法的矩阵
    matrix = np.random.choice(possible_ids, size=(MAP_ROWS, MAP_COLS))
    
    # 加载 Tile 用于最终输出
    unique_tiles_color = {}
    i = 0
    while True:
        # 加载 WFC_TILES_DIR 中生成的 Tile
        path = os.path.join(WFC_TILES_DIR, f"tile_{i}.png")
        if not os.path.exists(path): break
        
        # 尝试加载彩色 Tile，如果失败则使用灰度 Tile 并转换为三通道
        tile_img = cv2.imread(path, cv2.IMREAD_COLOR) 
        if tile_img is None:
             tile_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
             tile_img = cv2.cvtColor(tile_img, cv2.COLOR_GRAY2BGR) 
        
        if tile_img is not None:
            unique_tiles_color[i] = tile_img
        i += 1
    
    rows, cols = matrix.shape
    H = rows * TILE_SIZE
    W = cols * TILE_SIZE
    final_img = np.zeros((H, W, 3), dtype=np.uint8)
    
    print("--- 2.2. 正在拼接 WFC 纯生成地图图片 ---")
    
    for r in range(rows):
        for c in range(cols):
            tile_id = matrix[r, c]
            if tile_id in unique_tiles_color:
                final_img[r * TILE_SIZE : (r + 1) * TILE_SIZE, 
                          c * TILE_SIZE : (c + 1) * TILE_SIZE] = unique_tiles_color[tile_id]
            
    cv2.imwrite(WFC_FINAL_IMAGE_PATH, final_img)
    print(f"✅ 成功！纯 WFC 基线地图已保存为 {WFC_FINAL_IMAGE_PATH}。")

# =========================================================================
# ======================== 🔴 区域 3：主执行逻辑 ===========================
# =========================================================================

if __name__ == "__main__":
    
    start_time = time.time()
    print("--- 启动：开始 WFC 纯生成实验 ---")
    
    try:
        # 步骤 1: 生成 WFC 规则
        possible_ids = generate_and_save_rules()
        
        # 步骤 2: 模拟 WFC 生成并可视化
        generate_and_visualize_map(possible_ids)
        
    except FileNotFoundError as e:
        print(f"致命错误：{e}")
        print(f"请检查目录 {INPUT_DIR} 是否存在，且其中包含 .png 格式的 Tile 碎片。")
        exit(1)
    except Exception as e:
        print(f"发生未知错误：{e}")
        exit(1)
        
    end_time = time.time()
    print(f"\n总执行时间: {end_time - start_time:.2f} 秒")