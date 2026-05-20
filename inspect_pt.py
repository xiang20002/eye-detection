import torch
import os
import sys

def inspect_checkpoint(file_path, save_full_layers=False, output_file=None):
    print(f"\n{'='*60}")
    print(f"正在检查文件: {file_path}")
    print(f"{'='*60}")

    if not os.path.exists(file_path):
        print("❌ 错误: 文件不存在！请检查路径。")
        return

    try:
        # 加载文件，强制映射到 CPU 以免报错
        checkpoint = torch.load(file_path, map_location='cpu')
        
        print(f"✅ 文件加载成功！")
        print(f"类型: {type(checkpoint)}")
        
        # 情况 1: 如果是个字典 (常见情况)
        if isinstance(checkpoint, dict):
            print(f"\n🔑 包含的顶层键 (Top-level Keys):")
            print(f"{'-'*30}")
            for key in checkpoint.keys():
                print(f" - {key}")
            
            # 检查是否有 'state_dict' 或 'model'
            if 'state_dict' in checkpoint:
                print(f"\n📄 发现 'state_dict'，正在分析参数结构...")
                print_state_dict_summary(checkpoint['state_dict'])
                if save_full_layers:
                    save_full_layer_file(checkpoint['state_dict'], file_path, output_file)
            elif 'model' in checkpoint:
                print(f"\n📄 发现 'model' 键，正在分析...")
                # 有时候 state_dict 被保存在 'model' 键下
                if isinstance(checkpoint['model'], dict):
                    print_state_dict_summary(checkpoint['model'])
                    if save_full_layers:
                        save_full_layer_file(checkpoint['model'], file_path, output_file)
                else:
                    print(" - 'model' 键对应的值不是字典，可能是直接保存的模型对象。")
            else:
                # 也许它本身就是 state_dict
                print(f"\n🤔 这是一个普通字典，尝试将其作为 state_dict 分析...")
                print_state_dict_summary(checkpoint)
                if save_full_layers:
                    save_full_layer_file(checkpoint, file_path, output_file)
                
        # 情况 2: 如果直接是 state_dict (OrderedDict)
        elif isinstance(checkpoint, torch.nn.modules.module.Module):
             print("\n🤖 这是一个完整的 PyTorch 模型对象 (不是 state_dict)。")
             print(checkpoint)

        else:
            print(f"\n📦 文件内容不是字典，可能是其他数据类型: {type(checkpoint)}")

    except Exception as e:
        print(f"\n❌ 读取文件时发生错误: {e}")

def print_state_dict_summary(state_dict):
    """打印 state_dict 的层级和形状摘要"""
    print(f"{'-'*30}")
    print(f"{'层名称 (Layer Name)':<50} | {'形状 (Shape)'}")
    print(f"{'-'*30}")
    
    count = 0
    for key, value in state_dict.items():
        if torch.is_tensor(value):
            print(f"{key:<50} | {list(value.shape)}")
            count += 1
            if count >= 20:
                print(f"... (还有 {len(state_dict) - 20} 层未显示) ...")
                break
        else:
            print(f"{key:<50} | {type(value)}")

    print(f"{'-'*30}")
    print(f"总计参数层数: {len(state_dict)}")

def save_full_layer_file(state_dict, checkpoint_path, output_file=None):
    """将完整层信息保存到文本文件。"""
    if output_file is None:
        ckpt_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
        output_file = f"{ckpt_name}_full_layers.txt"

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("完整层信息导出\n")
            f.write("=" * 80 + "\n")
            f.write(f"checkpoint: {checkpoint_path}\n")
            f.write(f"总计参数层数: {len(state_dict)}\n\n")
            f.write(f"{'层名称 (Layer Name)':<60} | {'形状 (Shape)'}\n")
            f.write("-" * 80 + "\n")

            for key, value in state_dict.items():
                if torch.is_tensor(value):
                    f.write(f"{key:<60} | {list(value.shape)}\n")
                else:
                    f.write(f"{key:<60} | {type(value)}\n")

        print(f"\n📝 已生成完整层数文件: {output_file}")
    except Exception as e:
        print(f"\n❌ 写入完整层数文件失败: {e}")

if __name__ == "__main__":
    # 用法:
    # python inspect_pt.py <checkpoint_path>
    # python inspect_pt.py <checkpoint_path> --save-full-layers [output_file]
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        # 如果直接运行，请在这里修改默认路径
        file_path = "D:\\study\\program\\iris\\Framework\\DualEyeTracker\\weights\\checkpoint2.pt"
        # 或者
        # file_path = "all.git_ok"

    save_full_layers = "--save-full-layers" in sys.argv
    output_file = None

    if save_full_layers:
        flag_index = sys.argv.index("--save-full-layers")
        # 允许在命令后面追加输出文件名
        if len(sys.argv) > flag_index + 1:
            output_file = sys.argv[flag_index + 1]

    inspect_checkpoint(file_path, save_full_layers=save_full_layers, output_file=output_file)