import torch
import torchvision.utils as vutils
import os
# 【修改点1】：不再导入 device，只导入模型结构和参数
from train_gan import Generator, ngpu, nz 

# --- 配置 ---
NUM_IMAGES = 100         
OUTPUT_DIR = 'output_maps' 
MODEL_PATH = 'generator.pth' 

def generate():
    # 1. 准备文件夹
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # 【修改点2】：我们需要在这里自己定义设备，而不是去借用
    device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
    print(f"正在使用设备: {device}")

    # 2. 加载模型
    netG = Generator(ngpu).to(device)
    
    if os.path.exists(MODEL_PATH):
        # 加载权重
        # map_location 确保即使模型是在GPU训练的，也能正确加载（这里我们还在GPU上）
        netG.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"成功加载模型: {MODEL_PATH}")
    else:
        print("错误：找不到 generator.pth！请确认训练是否完成。")
        return

    netG.eval() 

    print(f"正在生成 {NUM_IMAGES} 张迷宫...")

    # 3. 批量生成
    with torch.no_grad():
        for i in range(NUM_IMAGES):
            noise = torch.randn(1, nz, 1, 1, device=device)
            fake_image = netG(noise)
            
            # 保存图片
            vutils.save_image(fake_image, f'{OUTPUT_DIR}/map_{i}.png', normalize=True)
            
            print(f"已生成 {i+1} / {NUM_IMAGES}")

    print(f"全部完成！请去 {OUTPUT_DIR} 文件夹查看结果。")

if __name__ == '__main__':
    generate()