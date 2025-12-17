import os
import cv2
import numpy as np

# --- 论文参数配置 ---
INPUT_DIR = 'semantic_maps'     # 刚才清洗好的图
OUTPUT_DIR = 'dataset/train'    # 最终喂给 AI 的训练集
WINDOW_SIZE = 64                # 论文定义的窗口大小 
STRIDE = 32                     # 步长 (50% 重叠) 
ENABLE_AUGMENT = True           # 开启 8 倍几何增强 

def augment_and_save(img_crop, base_name, r, c):
    """
    对单个切片进行 8 种几何变换并保存
    """
    transforms = []
    
    # 1. 基础旋转组 (0, 90, 180, 270)
    transforms.append(('orig', img_crop))
    transforms.append(('rot90', cv2.rotate(img_crop, cv2.ROTATE_90_CLOCKWISE)))
    transforms.append(('rot180', cv2.rotate(img_crop, cv2.ROTATE_180)))
    transforms.append(('rot270', cv2.rotate(img_crop, cv2.ROTATE_90_COUNTERCLOCKWISE)))
    
    # 2. 翻转组 (水平翻转后 + 旋转)
    flip = cv2.flip(img_crop, 1)
    transforms.append(('flip', flip))
    transforms.append(('flip_rot90', cv2.rotate(flip, cv2.ROTATE_90_CLOCKWISE)))
    transforms.append(('flip_rot180', cv2.rotate(flip, cv2.ROTATE_180)))
    transforms.append(('flip_rot270', cv2.rotate(flip, cv2.ROTATE_90_COUNTERCLOCKWISE)))
    
    # 保存所有变换
    for suffix, trans_img in transforms:
        # 过滤掉纯黑的切片（即全是背景，没有墙也没有路），减少无效数据训练
        # 阈值设为 1，只要有一点点内容(墙/宝箱)就保留
        if np.max(trans_img) > 0: 
            save_name = f"{base_name}_y{r}_x{c}_{suffix}.png"
            save_path = os.path.join(OUTPUT_DIR, save_name)
            cv2.imwrite(save_path, trans_img)
            return 1 # 计数
    return 0

def create_dataset():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"正在从 {INPUT_DIR} 读取数据...")
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.png')]
    
    total_samples = 0
    
    for filename in files:
        path = os.path.join(INPUT_DIR, filename)
        img = cv2.imread(path)
        if img is None: continue
        
        h, w, _ = img.shape
        base_name = os.path.splitext(filename)[0]
        
        # 滑动窗口切片核心逻辑
        # range(start, stop, step)
        count_per_map = 0
        for y in range(0, h - WINDOW_SIZE + 1, STRIDE):
            for x in range(0, w - WINDOW_SIZE + 1, STRIDE):
                crop = img[y:y+WINDOW_SIZE, x:x+WINDOW_SIZE]
                
                # 数据增强并保存
                if ENABLE_AUGMENT:
                    # 会生成 8 张图
                    saved_count = 0
                    # 这里稍微修改了上面的辅助函数逻辑，直接在循环里展开写更清晰
                    
                    # 变体列表
                    variants = [
                        crop,
                        cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE),
                        cv2.rotate(crop, cv2.ROTATE_180),
                        cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    ]
                    # 翻转后的变体
                    flip = cv2.flip(crop, 1)
                    variants.extend([
                        flip,
                        cv2.rotate(flip, cv2.ROTATE_90_CLOCKWISE),
                        cv2.rotate(flip, cv2.ROTATE_180),
                        cv2.rotate(flip, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    ])
                    
                    for idx, v_img in enumerate(variants):
                        # 过滤掉全是黑色的无效图块 (可选)
                        if np.sum(v_img) > 100: 
                            s_name = f"{base_name}_{y}_{x}_{idx}.png"
                            cv2.imwrite(os.path.join(OUTPUT_DIR, s_name), v_img)
                            saved_count += 1
                    count_per_map += saved_count
                else:
                    # 不增强，直接存
                    if np.sum(crop) > 100:
                        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}_{y}_{x}.png"), crop)
                        count_per_map += 1
                        
        print(f"地图 {filename}: 生成了 {count_per_map} 个样本")
        total_samples += count_per_map

    print("-" * 30)
    print(f"处理完成！总共生成训练样本数: {total_samples}")
    print(f"数据已保存在: {OUTPUT_DIR}")

if __name__ == '__main__':
    create_dataset()