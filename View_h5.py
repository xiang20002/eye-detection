import h5py
import numpy as np
import pandas as pd
import os
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class HDF5SingleDatasetExporter:
    """HDF5文件按文件夹读取单个文件导出工具"""
    
    def __init__(self, file_path):
        """
        初始化HDF5导出器
        
        参数:
            file_path: HDF5文件路径
        """
        self.file_path = file_path
        self.h5_file = None
        self.group_datasets = {}  # 存储每个组的数据集
        self.export_info = {
            'total_groups': 0,
            'total_datasets': 0,
            'exported_datasets': 0,
            'skipped_groups': 0,
            'warnings': []
        }
    
    def open_h5_file(self):
        """打开HDF5文件"""
        try:
            self.h5_file = h5py.File(self.file_path, 'r')
            print(f"✅ 成功打开HDF5文件: {os.path.basename(self.file_path)}")
            return True
        except Exception as e:
            print(f"❌ 无法打开HDF5文件: {e}")
            return False
    
    def analyze_h5_structure(self):
        """分析HDF5文件结构并收集每个组的第一个数据集"""
        if not self.h5_file:
            print("❌ HDF5文件未打开")
            return None
        
        print("\n📁 HDF5文件结构分析 (每个文件夹只读取一个文件):")
        print("=" * 70)
        
        # 获取所有组和数据集的映射
        self.group_datasets = {}
        
        def collect_datasets(name, obj):
            """收集每个组的第一个数据集"""
            if isinstance(obj, h5py.Group):
                # 获取该组下的所有数据集
                datasets_in_group = []
                for key in obj.keys():
                    if isinstance(obj[key], h5py.Dataset):
                        datasets_in_group.append((key, obj[key]))
                
                if datasets_in_group:
                    # 按名称排序，选择第一个数据集
                    datasets_in_group.sort(key=lambda x: x[0])
                    selected_dataset = datasets_in_group[0]
                    
                    # 存储数据集信息
                    dataset_obj = selected_dataset[1]
                    self.group_datasets[name] = {
                        'dataset_name': selected_dataset[0],
                        'full_path': f"{name}/{selected_dataset[0]}" if name != '/' else selected_dataset[0],
                        'dataset': dataset_obj,
                        'shape': dataset_obj.shape,
                        'dtype': str(dataset_obj.dtype),
                        'size': dataset_obj.size,
                        'ndim': dataset_obj.ndim,
                        'attributes': dict(dataset_obj.attrs),
                        'total_datasets_in_group': len(datasets_in_group)
                    }
                    
                    # 打印选择信息
                    indent = name.count('/') * '  '
                    print(f"{indent}📁 组: {name if name else '/'}")
                    print(f"{indent}  ├─ 选择的数据集: {selected_dataset[0]}")
                    print(f"{indent}  ├─ 形状: {dataset_obj.shape}")
                    print(f"{indent}  ├─ 类型: {dataset_obj.dtype}")
                    print(f"{indent}  └─ 组内共有 {len(datasets_in_group)} 个数据集")
                else:
                    # 组内没有数据集
                    indent = name.count('/') * '  '
                    print(f"{indent}📁 组: {name if name else '/'} (无数据集)")
        
        # 遍历所有组
        self.h5_file.visititems(collect_datasets)
        
        # 处理根组
        root_datasets = []
        for key in self.h5_file.keys():
            if isinstance(self.h5_file[key], h5py.Dataset):
                root_datasets.append((key, self.h5_file[key]))
        
        if root_datasets:
            root_datasets.sort(key=lambda x: x[0])
            selected_dataset = root_datasets[0]
            dataset_obj = selected_dataset[1]
            
            self.group_datasets['/'] = {
                'dataset_name': selected_dataset[0],
                'full_path': selected_dataset[0],
                'dataset': dataset_obj,
                'shape': dataset_obj.shape,
                'dtype': str(dataset_obj.dtype),
                'size': dataset_obj.size,
                'ndim': dataset_obj.ndim,
                'attributes': dict(dataset_obj.attrs),
                'total_datasets_in_group': len(root_datasets)
            }
            
            print(f"📁 根组: /")
            print(f"  ├─ 选择的数据集: {selected_dataset[0]}")
            print(f"  ├─ 形状: {dataset_obj.shape}")
            print(f"  ├─ 类型: {dataset_obj.dtype}")
            print(f"  └─ 根组共有 {len(root_datasets)} 个数据集")
        
        self.export_info['total_groups'] = len(self.group_datasets)
        self.export_info['total_datasets'] = sum(
            info['total_datasets_in_group'] for info in self.group_datasets.values()
        )
        
        print("=" * 70)
        print(f"📊 总计: {len(self.group_datasets)} 个组 (每个组选择1个数据集)")
        print(f"📊 文件中共有 {self.export_info['total_datasets']} 个数据集")
        
        return self.group_datasets
    
    def export_to_excel(self, output_path=None, max_rows_per_sheet=1000000, 
                       max_columns_per_sheet=16384, export_attributes=True):
        """
        将选定的数据集导出为Excel
        
        参数:
            output_path: 输出Excel文件路径
            max_rows_per_sheet: 每个工作表最大行数限制
            max_columns_per_sheet: 每个工作表最大列数限制
            export_attributes: 是否导出属性信息
        """
        if not self.h5_file:
            print("❌ 请先打开HDF5文件")
            return False
        
        if not self.group_datasets:
            print("⚠️ 没有找到可导出的数据集")
            return False
        
        # 设置输出路径
        if output_path is None:
            h5_dir = os.path.dirname(self.file_path)
            h5_name = os.path.splitext(os.path.basename(self.file_path))[0]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(h5_dir, f"{h5_name}_single_export_{timestamp}.xlsx")
        
        try:
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                print(f"\n💾 开始导出到Excel: {output_path}")
                
                # 1. 导出文件结构概览
                self._export_structure_summary(writer)
                
                # 2. 导出文件全局属性
                if export_attributes and self.h5_file.attrs:
                    self._export_attributes(writer, "File_Attributes", dict(self.h5_file.attrs))
                
                # 3. 导出每个组选择的数据集
                for group_path, dataset_info in self.group_datasets.items():
                    self._export_single_dataset(
                        writer, group_path, dataset_info, 
                        max_rows_per_sheet, max_columns_per_sheet, export_attributes
                    )
                
                # 4. 导出统计信息
                self._export_statistics(writer)
                
                print(f"\n✅ Excel文件已保存: {output_path}")
                print(f"📊 导出统计:")
                print(f"   成功导出: {self.export_info['exported_datasets']} 个数据集")
                print(f"   跳过组: {self.export_info['skipped_groups']} 个")
                
                if self.export_info['warnings']:
                    print(f"\n⚠️ 警告信息:")
                    for warning in self.export_info['warnings']:
                        print(f"   - {warning}")
                
                return True
                
        except Exception as e:
            print(f"❌ 导出Excel时出错: {e}")
            return False
    
    def _export_structure_summary(self, writer):
        """导出文件结构概览"""
        try:
            summary_data = []
            
            for group_path, dataset_info in self.group_datasets.items():
                group_name = group_path if group_path != '/' else '/ (根组)'
                shape_str = "×".join(str(d) for d in dataset_info['shape'])
                
                summary_data.append([
                    group_name,
                    dataset_info['dataset_name'],
                    dataset_info['full_path'],
                    shape_str,
                    dataset_info['ndim'],
                    dataset_info['dtype'],
                    f"{dataset_info['size']:,}",
                    dataset_info['total_datasets_in_group'],
                    len(dataset_info['attributes'])
                ])
            
            summary_df = pd.DataFrame(
                summary_data,
                columns=['组名称', '数据集名称', '完整路径', '形状', '维度', 
                        '数据类型', '元素数量', '组内数据集总数', '属性数量']
            )
            
            # 设置列宽
            col_widths = [20, 20, 40, 15, 10, 15, 15, 15, 10]
            
            # 写入Excel
            summary_df.to_excel(writer, sheet_name='文件结构概览', index=False)
            
            # 调整列宽
            worksheet = writer.sheets['文件结构概览']
            for i, width in enumerate(col_widths):
                worksheet.column_dimensions[chr(65 + i)].width = width
            
            print("📋 已生成: 文件结构概览工作表")
            
        except Exception as e:
            print(f"⚠️ 导出文件结构概览时出错: {e}")
    
    def _export_attributes(self, writer, sheet_name, attributes):
        """导出属性信息"""
        try:
            if not attributes:
                return
            
            attrs_df = pd.DataFrame(
                list(attributes.items()),
                columns=['属性名称', '属性值']
            )
            
            # 处理属性值，确保可以写入Excel
            for i, value in enumerate(attrs_df['属性值']):
                if isinstance(value, (bytes, np.bytes_)):
                    try:
                        attrs_df.at[i, '属性值'] = value.decode('utf-8')
                    except:
                        attrs_df.at[i, '属性值'] = str(value)
                elif isinstance(value, (np.ndarray, list, tuple)):
                    attrs_df.at[i, '属性值'] = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
            
            attrs_df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # 调整列宽
            worksheet = writer.sheets[sheet_name]
            worksheet.column_dimensions['A'].width = 25
            worksheet.column_dimensions['B'].width = 50
            
            print(f"🏷️  已生成: {sheet_name} 工作表")
            
        except Exception as e:
            print(f"⚠️ 导出属性时出错: {e}")
    
    def _export_single_dataset(self, writer, group_path, dataset_info, max_rows, max_cols, export_attrs):
        """导出单个数据集"""
        dataset_name = dataset_info['dataset_name']
        full_path = dataset_info['full_path']
        
        # 检查数据大小是否超过限制
        if dataset_info['size'] > max_rows * max_cols:
            warning_msg = f"数据集 '{dataset_name}' 太大 ({dataset_info['size']:,} 元素)，跳过导出"
            print(f"⚠️  {warning_msg}")
            self.export_info['warnings'].append(warning_msg)
            self.export_info['skipped_groups'] += 1
            return
        
        try:
            # 读取数据
            data = dataset_info['dataset'][:]
            
            # 创建工作表名称
            if group_path == '/':
                sheet_name = f"根组_{dataset_name}"
            else:
                # 使用组名和数据集名创建工作表名称
                group_name = re.sub(r'[\\/*?:\[\]]', '_', group_path.strip('/'))
                if group_name:
                    sheet_name = f"{group_name}_{dataset_name}"
                else:
                    sheet_name = dataset_name
            
            # 限制工作表名称长度
            if len(sheet_name) > 31:
                sheet_name = sheet_name[:31]
            
            print(f"\n📊 正在导出: {full_path}")
            print(f"   工作表名称: {sheet_name}")
            print(f"   数据形状: {data.shape}")
            
            # 处理不同维度的数据
            df = self._process_data_to_dataframe(data, dataset_info)
            
            # 写入Excel
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # 调整列宽
            self._adjust_column_widths(writer.sheets[sheet_name])
            
            self.export_info['exported_datasets'] += 1
            print(f"✅ 已导出: {sheet_name}")
            
            # 导出数据集属性
            if export_attrs and dataset_info['attributes']:
                attrs_sheet_name = f"{sheet_name[:25]}_属性"
                self._export_attributes(writer, attrs_sheet_name, dataset_info['attributes'])
                
        except Exception as e:
            error_msg = f"导出数据集 '{dataset_name}' 时出错: {e}"
            print(f"❌ {error_msg}")
            self.export_info['warnings'].append(error_msg)
            self.export_info['skipped_groups'] += 1
    
    def _process_data_to_dataframe(self, data, dataset_info):
        """将数据转换为DataFrame"""
        if dataset_info['ndim'] == 0:  # 标量
            df = pd.DataFrame({'值': [data]})
        elif dataset_info['ndim'] == 1:  # 一维数组
            df = pd.DataFrame(data, columns=['值'])
            df.index.name = '索引'
            df.reset_index(inplace=True)
        elif dataset_info['ndim'] == 2:  # 二维数组
            df = pd.DataFrame(data)
            # 添加行列索引说明
            df.columns = [f'列_{i}' for i in range(df.shape[1])]
            df.index.name = '行索引'
            df.reset_index(inplace=True)
        else:  # 三维及以上，展平处理
            # 将高维数据展平为2D
            flat_data = data.reshape(-1, data.shape[-1])
            df = pd.DataFrame(flat_data)
            
            # 添加原始形状信息
            shape_info = f"原始形状: {dataset_info['shape']} (已展平)"
            print(f"⚠️  注意: 数据已从 {dataset_info['shape']} 展平为 {df.shape}")
            
            # 添加说明行
            df = pd.concat([pd.DataFrame([shape_info] + [''] * (df.shape[1] - 1), 
                                      index=df.columns).T, df], ignore_index=True)
        
        return df
    
    def _adjust_column_widths(self, worksheet):
        """调整Excel列宽"""
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if cell.value:
                        max_length = max(max_length, len(str(cell.value)))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width
    
    def _export_statistics(self, writer):
        """导出统计信息工作表"""
        try:
            stats_data = [
                ["HDF5文件", os.path.basename(self.file_path)],
                ["导出时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                ["导出模式", "每个文件夹只读取一个文件"],
                ["总组数", self.export_info['total_groups']],
                ["总数据集数", self.export_info['total_datasets']],
                ["已导出数据集", self.export_info['exported_datasets']],
                ["跳过组数", self.export_info['skipped_groups']],
                ["总警告数", len(self.export_info['warnings'])]
            ]
            
            stats_df = pd.DataFrame(stats_data, columns=['项目', '值'])
            stats_df.to_excel(writer, sheet_name='导出统计', index=False)
            
            print("📈 已生成: 导出统计工作表")
            
        except Exception as e:
            print(f"⚠️ 导出统计信息时出错: {e}")
    
    def close(self):
        """关闭HDF5文件"""
        if self.h5_file:
            self.h5_file.close()
            print("✅ HDF5文件已关闭")


def main():
    """主函数"""
    print("=" * 70)
    print("     HDF5文件按文件夹读取单个文件导出工具")
    print("   (每个文件夹/组只读取第一个数据集)")
    print("=" * 70)
    
    # 输入文件路径
    file_path = input("请输入HDF5文件路径: ").strip()
    
    # 如果路径包含引号，移除它们
    if file_path.startswith('"') and file_path.endswith('"'):
        file_path = file_path[1:-1]
    elif file_path.startswith("'") and file_path.endswith("'"):
        file_path = file_path[1:-1]
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return
    
    # 创建导出器
    exporter = HDF5SingleDatasetExporter(file_path)
    
    # 打开HDF5文件
    if not exporter.open_h5_file():
        return
    
    try:
        # 分析文件结构
        print("\n🔍 正在分析文件结构...")
        structure = exporter.analyze_h5_structure()
        
        if not structure:
            print("⚠️ 文件中没有找到任何数据集")
            exporter.close()
            return
        
        # 询问导出选项
        print("\n📝 导出选项:")
        print("1. 导出选定数据集到Excel (默认)")
        print("2. 仅查看结构，不导出")
        
        choice = input("请选择 [1/2]: ").strip() or "1"
        
        if choice == "2":
            print("✅ 结构分析完成，程序结束")
        else:
            # 导出到Excel
            print("\n📁 选择输出位置:")
            print("1. 自动生成输出文件 (默认)")
            print("2. 自定义输出路径")
            
            output_choice = input("请选择 [1/2]: ").strip() or "1"
            
            if output_choice == "2":
                output_path = input("请输入输出Excel文件路径: ").strip()
                
                # 如果路径包含引号，移除它们
                if output_path.startswith('"') and output_path.endswith('"'):
                    output_path = output_path[1:-1]
                elif output_path.startswith("'") and output_path.endswith("'"):
                    output_path = output_path[1:-1]
                
                # 确保扩展名正确
                if not output_path.lower().endswith('.xlsx'):
                    output_path += '.xlsx'
                
                # 检查目录是否存在
                output_dir = os.path.dirname(output_path)
                if output_dir and not os.path.exists(output_dir):
                    os.makedirs(output_dir)
            else:
                output_path = None  # 自动生成
            
            # 执行导出
            print("\n🚀 开始导出...")
            success = exporter.export_to_excel(
                output_path=output_path,
                max_rows_per_sheet=1000000,
                max_columns_per_sheet=16384,
                export_attributes=True
            )
            
            if success:
                if output_path:
                    print(f"\n🎉 导出完成！文件已保存到: {output_path}")
                else:
                    # 获取生成的路径
                    h5_dir = os.path.dirname(file_path)
                    h5_name = os.path.splitext(os.path.basename(file_path))[0]
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_path = os.path.join(h5_dir, f"{h5_name}_single_export_{timestamp}.xlsx")
                    print(f"\n🎉 导出完成！文件已保存到: {output_path}")
                
                # 询问是否打开文件
                open_file = input("是否打开生成的Excel文件？ [y/N]: ").strip().lower()
                if open_file in ['y', 'yes']:
                    try:
                        os.startfile(output_path)  # Windows
                    except:
                        try:
                            import subprocess
                            subprocess.run(['open', output_path])  # macOS
                        except:
                            print("⚠️ 无法自动打开文件，请手动打开")
    
    finally:
        # 关闭文件
        exporter.close()


def batch_export_single_datasets(h5_file_path, output_excel_path=None):
    """
    批量导出HDF5文件中每个组的单个数据集到Excel
    
    参数:
        h5_file_path: HDF5文件路径
        output_excel_path: 输出Excel文件路径（可选）
    
    返回:
        布尔值，表示是否导出成功
    """
    exporter = HDF5SingleDatasetExporter(h5_file_path)
    
    if not exporter.open_h5_file():
        return False
    
    try:
        # 分析文件结构
        exporter.analyze_h5_structure()
        
        # 执行导出
        success = exporter.export_to_excel(
            output_path=output_excel_path,
            max_rows_per_sheet=1000000,
            max_columns_per_sheet=16384,
            export_attributes=True
        )
        
        return success
    finally:
        exporter.close()


# 高级版本：允许选择不同的数据集选择策略
class AdvancedHDF5Exporter(HDF5SingleDatasetExporter):
    """高级HDF5导出器，支持不同的数据集选择策略"""
    
    def __init__(self, file_path):
        super().__init__(file_path)
        self.selection_strategy = "first"  # 默认选择第一个数据集
    
    def set_selection_strategy(self, strategy):
        """
        设置数据集选择策略
        
        参数:
            strategy: 选择策略，可选值:
                - "first": 选择每个组的第一个数据集（按名称排序）
                - "last": 选择每个组的最后一个数据集（按名称排序）
                - "largest": 选择每个组中元素数量最多的数据集
                - "smallest": 选择每个组中元素数量最少的数据集
        """
        valid_strategies = ["first", "last", "largest", "smallest"]
        if strategy not in valid_strategies:
            raise ValueError(f"策略必须是以下之一: {valid_strategies}")
        
        self.selection_strategy = strategy
        print(f"✅ 已设置选择策略: {strategy}")
    
    def analyze_h5_structure(self):
        """使用指定策略分析HDF5文件结构"""
        if not self.h5_file:
            print("❌ HDF5文件未打开")
            return None
        
        print(f"\n📁 HDF5文件结构分析 (策略: {self.selection_strategy})")
        print("=" * 70)
        
        self.group_datasets = {}
        
        def collect_datasets(name, obj):
            """根据策略收集每个组的数据集"""
            if isinstance(obj, h5py.Group):
                # 获取该组下的所有数据集
                datasets_in_group = []
                for key in obj.keys():
                    if isinstance(obj[key], h5py.Dataset):
                        dataset_obj = obj[key]
                        datasets_in_group.append({
                            'name': key,
                            'object': dataset_obj,
                            'size': dataset_obj.size
                        })
                
                if datasets_in_group:
                    # 根据策略选择数据集
                    selected_dataset = self._select_dataset_by_strategy(datasets_in_group)
                    
                    # 存储数据集信息
                    dataset_obj = selected_dataset['object']
                    self.group_datasets[name] = {
                        'dataset_name': selected_dataset['name'],
                        'full_path': f"{name}/{selected_dataset['name']}" if name != '/' else selected_dataset['name'],
                        'dataset': dataset_obj,
                        'shape': dataset_obj.shape,
                        'dtype': str(dataset_obj.dtype),
                        'size': dataset_obj.size,
                        'ndim': dataset_obj.ndim,
                        'attributes': dict(dataset_obj.attrs),
                        'total_datasets_in_group': len(datasets_in_group),
                        'selection_strategy': self.selection_strategy
                    }
                    
                    # 打印选择信息
                    indent = name.count('/') * '  '
                    print(f"{indent}📁 组: {name if name else '/'}")
                    print(f"{indent}  ├─ 选择的数据集: {selected_dataset['name']} ({self.selection_strategy}策略)")
                    print(f"{indent}  ├─ 形状: {dataset_obj.shape}")
                    print(f"{indent}  └─ 组内共有 {len(datasets_in_group)} 个数据集")
        
        # 遍历所有组
        self.h5_file.visititems(collect_datasets)
        
        # 处理根组
        root_datasets = []
        for key in self.h5_file.keys():
            if isinstance(self.h5_file[key], h5py.Dataset):
                dataset_obj = self.h5_file[key]
                root_datasets.append({
                    'name': key,
                    'object': dataset_obj,
                    'size': dataset_obj.size
                })
        
        if root_datasets:
            selected_dataset = self._select_dataset_by_strategy(root_datasets)
            dataset_obj = selected_dataset['object']
            
            self.group_datasets['/'] = {
                'dataset_name': selected_dataset['name'],
                'full_path': selected_dataset['name'],
                'dataset': dataset_obj,
                'shape': dataset_obj.shape,
                'dtype': str(dataset_obj.dtype),
                'size': dataset_obj.size,
                'ndim': dataset_obj.ndim,
                'attributes': dict(dataset_obj.attrs),
                'total_datasets_in_group': len(root_datasets),
                'selection_strategy': self.selection_strategy
            }
            
            print(f"📁 根组: /")
            print(f"  ├─ 选择的数据集: {selected_dataset['name']} ({self.selection_strategy}策略)")
            print(f"  ├─ 形状: {dataset_obj.shape}")
            print(f"  └─ 根组共有 {len(root_datasets)} 个数据集")
        
        self.export_info['total_groups'] = len(self.group_datasets)
        self.export_info['total_datasets'] = sum(
            info['total_datasets_in_group'] for info in self.group_datasets.values()
        )
        
        print("=" * 70)
        print(f"📊 总计: {len(self.group_datasets)} 个组 (每个组选择1个数据集)")
        print(f"📊 文件中共有 {self.export_info['total_datasets']} 个数据集")
        
        return self.group_datasets
    
    def _select_dataset_by_strategy(self, datasets):
        """根据策略选择数据集"""
        if self.selection_strategy == "first":
            # 按名称排序选择第一个
            datasets.sort(key=lambda x: x['name'])
            return datasets[0]
        elif self.selection_strategy == "last":
            # 按名称排序选择最后一个
            datasets.sort(key=lambda x: x['name'])
            return datasets[-1]
        elif self.selection_strategy == "largest":
            # 选择元素最多的数据集
            return max(datasets, key=lambda x: x['size'])
        elif self.selection_strategy == "smallest":
            # 选择元素最少的数据集
            return min(datasets, key=lambda x: x['size'])
        else:
            # 默认选择第一个
            datasets.sort(key=lambda x: x['name'])
            return datasets[0]


# 使用示例
if __name__ == "__main__":
    # 方法1: 使用基本版本（默认选择每个组的第一个数据集）
    main()
    
    # 方法2: 使用高级版本（可配置选择策略）
    # file_path = "C:\\Users\\向世全\\Desktop\\MICHE_test.h5"
    # exporter = AdvancedHDF5Exporter(file_path)
    # exporter.open_h5_file()
    # exporter.set_selection_strategy("largest")  # 选择每个组中最大的数据集
    # exporter.analyze_h5_structure()
    # exporter.export_to_excel()
    # exporter.close()