#!/usr/bin/env python3
"""
将 IP102 数据集组织成 Places_LT 格式的脚本 (并发版)
"""

import os
import shutil
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
try:
    from tqdm import tqdm
except ImportError:
    print("建议安装 tqdm 以显示进度条: pip install tqdm")
    # 如果没有安装 tqdm，定义一个简单的替代品
    def tqdm(iterable, total=None, desc=""):
        return iterable

# 路径配置
IP102_SOURCE = "/mnt/afs/hutao3/.cache/kagglehub/datasets/rtlmhjbn/ip02-dataset/versions/1"
IP102_TARGET = "/mnt/afs/hutao3/code/LIFT-plus/datasets/IP102"
# 并发线程数，对于文件IO操作，通常设置为 CPU 核心数 * 4 或更高
MAX_WORKERS = os.cpu_count() * 4 if os.cpu_count() else 16

def read_classes(classes_file):
    """读取类别文件，返回类别名称列表"""
    classes = []
    with open(classes_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) >= 2:
                class_name = parts[1].strip()
                class_name = class_name.lower().replace(' ', '_')
                while '__' in class_name:
                    class_name = class_name.replace('__', '_')
                class_name = class_name.strip('_')
                classes.append(class_name)
            elif len(parts) == 1:
                classes.append(f"class_{parts[0]}")
    return classes

def convert_txt_file(source_txt, target_txt, classes, split_name):
    """转换 txt 文件格式 (文本处理很快，无需并发)"""
    os.makedirs(os.path.dirname(target_txt), exist_ok=True)
    
    line_count = 0
    with open(source_txt, 'r', encoding='utf-8') as f_in, \
         open(target_txt, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                filename = parts[0]
                class_idx = int(parts[1])
                
                if class_idx < len(classes):
                    class_name = classes[class_idx]
                    new_line = f"{split_name}/{class_name}/{filename} {class_idx}\n"
                    f_out.write(new_line)
                    line_count += 1
                else:
                    pass # 静默跳过错误
    return line_count

def process_single_class(args):
    """处理单个类别的图片复制任务 (用于线程池)"""
    source_class_dir, target_class_dir = args
    
    if not os.path.exists(source_class_dir):
        return 0

    os.makedirs(target_class_dir, exist_ok=True)
    copied_count = 0
    
    # 获取源目录下所有文件
    try:
        files = os.listdir(source_class_dir)
    except OSError:
        return 0

    for filename in files:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            source_file = os.path.join(source_class_dir, filename)
            target_file = os.path.join(target_class_dir, filename)
            
            # 只有当目标文件不存在时才复制
            if not os.path.exists(target_file):
                try:
                    shutil.copy2(source_file, target_file)
                    copied_count += 1
                except Exception as e:
                    print(f"\n复制失败: {filename} -> {e}", file=sys.stderr)
    
    return copied_count

def copy_images_concurrent(source_dir, target_dir, classes, split_name):
    """并发复制图片文件"""
    source_split_dir = os.path.join(source_dir, "classification", split_name)
    target_split_dir = os.path.join(target_dir, split_name)
    
    if not os.path.exists(source_split_dir):
        print(f"警告: 源目录不存在: {source_split_dir}", file=sys.stderr)
        return 0
    
    total_copied = 0
    tasks = []

    # 准备任务列表
    for class_idx, class_name in enumerate(classes):
        source_class_dir = os.path.join(source_split_dir, str(class_idx))
        target_class_dir = os.path.join(target_split_dir, class_name)
        tasks.append((source_class_dir, target_class_dir))

    print(f"      正在使用 {MAX_WORKERS} 个线程并发处理 {len(classes)} 个类别...")

    # 使用线程池执行
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_class = {executor.submit(process_single_class, task): task for task in tasks}
        
        # 使用 tqdm 显示进度
        for future in tqdm(as_completed(future_to_class), total=len(tasks), desc=f"复制 {split_name}", unit="class"):
            try:
                count = future.result()
                total_copied += count
            except Exception as e:
                print(f"\n处理类别时发生异常: {e}", file=sys.stderr)

    return total_copied

def main():
    copy_images_flag = '--copy-images' in sys.argv or '-c' in sys.argv
    
    print("=" * 60)
    print(f"开始组织 IP102 数据集 (并发模式: {MAX_WORKERS} 线程)")
    print("=" * 60)
    
    classes_file = os.path.join(IP102_SOURCE, "classes.txt")
    print(f"\n[1/4] 读取类别文件: {classes_file}")
    if not os.path.exists(classes_file):
        print(f"错误: 类别文件不存在: {classes_file}", file=sys.stderr)
        sys.exit(1)
    
    classes = read_classes(classes_file)
    print(f"      找到 {len(classes)} 个类别")
    
    os.makedirs(IP102_TARGET, exist_ok=True)
    print(f"\n[2/4] 创建目标目录: {IP102_TARGET}")
    
    classnames_file = os.path.join(IP102_TARGET, "classnames.txt")
    print(f"\n[3/4] 生成类别名称文件: {classnames_file}")
    with open(classnames_file, 'w', encoding='utf-8') as f:
        for class_name in classes:
            f.write(f"{class_name}\n")
    
    print(f"\n[4/4] 转换文件并处理图片...")
    total_lines = {}
    for split in ['train', 'val', 'test']:
        source_txt = os.path.join(IP102_SOURCE, f"{split}.txt")
        target_txt = os.path.join(IP102_TARGET, f"{split}.txt")
        
        if os.path.exists(source_txt):
            # 1. 转换 TXT (无需并发，非常快)
            line_count = convert_txt_file(source_txt, target_txt, classes, split)
            total_lines[split] = line_count
            print(f"      [{split}] TXT 转换完成: {line_count} 行")
            
            # 2. 复制图片 (并发)
            if copy_images_flag:
                copied = copy_images_concurrent(IP102_SOURCE, IP102_TARGET, classes, split)
                print(f"      [{split}] 图片复制完成: 共 {copied} 张")
            else:
                print(f"      [{split}] 跳过图片复制")
        else:
            print(f"      警告: 源文件不存在: {source_txt}", file=sys.stderr)
    
    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)
    
    if not copy_images_flag:
        print("\n提示: 使用 --copy-images 或 -c 参数可以复制图片文件到目标目录")

if __name__ == "__main__":
    main()