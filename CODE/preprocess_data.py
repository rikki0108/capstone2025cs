import cv2
import numpy as np
import os

# --- 配置 ---
INPUT_DIR = 'raw_maps'
OUTPUT_DIR = 'semantic_maps'

# 定义语义颜色
COLOR_WALL = [255, 255, 255]     # 墙
COLOR_CHEST = [255, 0, 0]        # 宝箱 (蓝)
COLOR_SAFEROOM = [0, 255, 0]     # 安全屋 (绿)
COLOR_FLOOR = [0, 0, 0]          # 地面 (黑)

def process_clean_map(image_path, save_path):
    img = cv2.imread(image_path)
    if img is None: return

    # 1. 颜色提取 (HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 墙壁 (白色) - 这种图的白色非常纯，阈值可以很高
    mask_wall = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 50, 255]))
    
    # 宝箱 (黄色/橘色)
    mask_chest = cv2.inRange(hsv, np.array([10, 100, 100]), np.array([40, 255, 255]))
    
    # 绿色全家桶 (包含 S、路径线、数字圈)
    mask_green_raw = cv2.inRange(hsv, np.array([40, 50, 50]), np.array([80, 255, 255]))

    # 2. 关键步骤：把“线”剪断，只留“块”
    # kernel 的大小决定了“剪刀”的力度。
    # (3,3) 适合去掉细线；如果 S 被剪坏了，改小一点；如果线还在，改大一点。
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    
    # 【开运算】：先腐蚀(剪细线) -> 再膨胀(恢复S的形状)
    mask_s_icon = cv2.morphologyEx(mask_green_raw, cv2.MORPH_OPEN, kernel, iterations=2)

    # 3. 进一步过滤：去掉太小的噪点 (比如绿色的数字圆圈，如果它们比S小的话)
    # 如果你想保留数字圆圈作为节点，可以注释掉下面这几行
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_s_icon, connectivity=8)
    clean_mask_s = np.zeros_like(mask_s_icon)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        # 假设 S 图标的面积至少有 50 像素，小于这个的可能是数字或者残留渣滓
        if area > 50: 
            clean_mask_s[labels == i] = 255

    # 4. 合成
    h, w, _ = img.shape
    semantic_img = np.zeros((h, w, 3), np.uint8) # 默认全黑(地板)

    semantic_img[mask_wall > 0] = COLOR_WALL
    semantic_img[clean_mask_s > 0] = COLOR_SAFEROOM # 用处理好的S掩膜
    semantic_img[mask_chest > 0] = COLOR_CHEST

    cv2.imwrite(save_path, semantic_img)
    print(f"已处理: {save_path}")

# --- 执行 ---
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

for filename in os.listdir(INPUT_DIR):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        process_clean_map(os.path.join(INPUT_DIR, filename), 
                          os.path.join(OUTPUT_DIR, os.path.splitext(filename)[0] + '.png'))