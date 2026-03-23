import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from accelerate import Accelerator
from data_provider.data_factory import data_provider
from models import TimeLLM

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def get_args():
    parser = argparse.ArgumentParser(description='Time-LLM-Test')
    
    # --- Basic Config ---
    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--is_training', type=int, default=0) 
    parser.add_argument('--model_id', type=str, default='EV_Multi_Stations_Test')
    parser.add_argument('--model', type=str, default='TimeLLM')
    
    # --- Data Config ---
    parser.add_argument('--data', type=str, default='EV_Data')
    parser.add_argument('--root_path', type=str, default='./dataset/EV_Data/')
    parser.add_argument('--data_path', type=str, default='EV_Load_Cleaned.csv')
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='Station_10', help='target feature')
    parser.add_argument('--freq', type=str, default='h', help='freq')
    parser.add_argument('--loader', type=str, default='modal', help='dataset type')
    parser.add_argument('--percent', type=int, default=100, help='percent')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

    # --- Dimensions ---
    # 这里即使填错了，如果加载的是 checkpoint_state，参数会被覆盖或忽略
    INPUT_VARS = 107 
    parser.add_argument('--enc_in', type=int, default=INPUT_VARS)
    parser.add_argument('--dec_in', type=int, default=INPUT_VARS)
    parser.add_argument('--c_out', type=int, default=INPUT_VARS)
    
    # --- Model Config ---
    parser.add_argument('--d_model', type=int, default=16)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=32)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--factor', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--output_attention', action='store_true')
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--prompt_domain', type=int, default=0)
    
    # --- LLM Config ---
    parser.add_argument('--llm_model', type=str, default='GPT2')
    parser.add_argument('--llm_dim', type=int, default=768)
    parser.add_argument('--llm_layers', type=int, default=6) 
    
    # --- Forecasting Task ---
    parser.add_argument('--seq_len', type=int, default=512)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)

    # --- Optimization ---
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--eval_batch_size', type=int, default=8)

    return parser.parse_args([]) 

def main():
    args = get_args()
    accelerator = Accelerator()
    
    print(">>> 1. 正在加载测试数据...")
    test_data, test_loader = data_provider(args, 'test')
    
    print(">>> 2. 正在初始化模型...")
    if args.llm_model == 'GPT2' and os.path.exists('./gpt2'):
        try:
            from transformers import GPT2Model, GPT2Config
            config = GPT2Config.from_pretrained('./gpt2')
            _ = GPT2Model.from_pretrained('./gpt2', config=config)
        except:
            pass
            
    model = TimeLLM.Model(args).float()
    
    # 寻找 Checkpoint
    checkpoint_dir = './checkpoints/'
    list_of_folders = glob.glob(os.path.join(checkpoint_dir, 'long_term_forecast_*'))
    if not list_of_folders:
        print("错误：没找到 checkpoint 文件夹！")
        return
    latest_folder = max(list_of_folders, key=os.path.getctime)
    
    checkpoint_path = os.path.join(latest_folder, 'checkpoint.pth')
    state_path = os.path.join(latest_folder, 'checkpoint_state.pth')
    
    # 加载逻辑
    loaded = False
    if os.path.exists(checkpoint_path):
        print(f">>> 3. 尝试加载最佳模型: {checkpoint_path}")
        try:
            model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
            print("成功加载 checkpoint.pth")
            loaded = True
        except Exception as e:
            print(f"加载 checkpoint.pth 失败: {e}")

    if not loaded and os.path.exists(state_path):
        print(f">>> 3. 尝试加载训练状态: {state_path}")
        try:
            # 兼容不同 pytorch 版本
            try:
                state = torch.load(state_path, map_location='cpu', weights_only=False)
            except TypeError:
                state = torch.load(state_path, map_location='cpu')
                
            model.load_state_dict(state['model'])
            print("成功从 checkpoint_state.pth 恢复模型参数")
            loaded = True
        except Exception as e:
            print(f"加载状态文件失败: {e}")

    if not loaded:
        print("错误：无法加载任何模型文件！")
        return

    model.eval()
    model.to(accelerator.device)
    
    preds = []
    trues = []
    
    print(">>> 4. 开始推理...")
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
            # [调试] 检查数据加载出来的形状
            if i == 0:
                print(f" [DEBUG] Batch 0 - batch_y 原始形状: {batch_y.shape}")
                
            batch_x = batch_x.float().to(accelerator.device)
            batch_y = batch_y.float()
            batch_x_mark = batch_x_mark.float().to(accelerator.device)
            batch_y_mark = batch_y_mark.float().to(accelerator.device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(accelerator.device)

            if args.output_attention:
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            # [重要] 这里的切片逻辑决定了保留多少特征
            # 如果 args.features == 'MS' (多变量预测单变量)，f_dim = -1，只保留最后一列
            # 如果 args.features == 'M' (多变量预测多变量)，f_dim = 0，保留所有列
            f_dim = -1 if args.features == 'MS' else 0
            
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]

            if i == 0:
                print(f" [DEBUG] Batch 0 - outputs 切片后形状: {outputs.shape}")

            outputs = outputs.detach().cpu().numpy()
            batch_y = batch_y.detach().cpu().numpy()

            preds.append(outputs)
            trues.append(batch_y)
            
            if (i+1) % 50 == 0:
                print(f"\r已处理 Batch {i+1}/{len(test_loader)}", end="")

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    print(f"\n>>> 推理完成！")
    print(f"预测形状: {preds.shape}") # (Sample, 96, Feature)
    print(f"真实形状: {trues.shape}")

    # Visualization (自动纠错版)
    num_features = preds.shape[2]
    
    # 你的目标是 Station_10 (假设是索引8)
    target_idx = 8 
    
    # 【自动纠错逻辑】
    if target_idx >= num_features:
        print(f"\n[警告] 目标索引 {target_idx} 超出范围 (特征数只有 {num_features})。")
        print("这说明模型输出维度比预期的少，将自动切换为展示第 0 列数据。")
        target_idx = 0
        
    sample_idx = 0 # 展示第一个样本
    
    plt.figure(figsize=(12, 6))
    plt.plot(trues[sample_idx, :, target_idx], label='真实值 (GroundTruth)', color='blue')
    plt.plot(preds[sample_idx, :, target_idx], label='预测值 (Prediction)', color='red', linestyle='--')
    
    plt.title(f'预测结果对比 (Sample {sample_idx}, Feature {target_idx})')
    plt.xlabel('未来时间步 (96 hours)')
    plt.ylabel('负荷数值 (归一化后)')
    plt.legend()
    plt.grid(True)
    
    save_path = 'checkpoint_result.png'
    plt.savefig(save_path)
    print(f"\n>>> 结果图已保存为: {save_path}")
    print("请在文件管理器中打开该图片查看效果！")
    
    # 尝试显示（如果有GUI）
    try:
        plt.show()
    except:
        pass

if __name__ == '__main__':
    main()