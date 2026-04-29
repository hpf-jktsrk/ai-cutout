"""
white_to_transparent.py - 白底转透明通用工具

用法:
  python white_to_transparent.py 图.jpg                       # 默认输出 图_out.png
  python white_to_transparent.py 图.jpg 结果.png              # 指定输出
  python white_to_transparent.py ./input ./output             # 批量处理文件夹
  python white_to_transparent.py 图.jpg -t 250 -s 15          # 自定义参数
  python white_to_transparent.py 图.jpg --no-soft             # 关闭边缘柔化
"""

import argparse
import sys
from pathlib import Path
from PIL import Image
import numpy as np

SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'}


def remove_white_bg(input_path, output_path, threshold=240, soft_range=10):
    """
    把白色背景变透明
    
    参数:
        threshold: 白色阈值 0-255,越高越只对绝对白生效(默认 240)
        soft_range: 边缘柔化范围,设 0 关闭(默认 10)
    """
    try:
        img = Image.open(input_path).convert("RGBA")
    except Exception as e:
        print(f"  [失败] 无法打开 {input_path.name}: {e}")
        return False
    
    arr = np.array(img)
    
    # 用 RGB 三通道最小值衡量"白度"——只有三个通道都接近 255 才算白
    # 这样能避免把浅黄、浅蓝等带颜色倾向的"近白"误判成纯白
    whiteness = arr[:, :, :3].min(axis=2)
    
    # 默认完全不透明
    alpha = np.full_like(whiteness, 255, dtype=np.uint8)
    
    # 柔化区:在 [threshold-soft_range, threshold) 范围线性渐变透明
    if soft_range > 0:
        soft_mask = (whiteness >= threshold - soft_range) & (whiteness < threshold)
        alpha[soft_mask] = (255 * (threshold - whiteness[soft_mask]) / soft_range).astype(np.uint8)
    
    # 完全透明区:超过阈值的纯白
    alpha[whiteness >= threshold] = 0
    
    arr[:, :, 3] = alpha
    
    # 输出强制 PNG(JPG 不支持透明)
    output_path = Path(output_path)
    if output_path.suffix.lower() != '.png':
        output_path = output_path.with_suffix('.png')
    
    Image.fromarray(arr).save(output_path, "PNG")
    return True


def process_folder(input_dir, output_dir, threshold, soft_range):
    """批量处理文件夹"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files = [f for f in input_dir.iterdir() 
             if f.is_file() and f.suffix.lower() in SUPPORTED_FORMATS]
    
    if not files:
        print(f"在 {input_dir} 没找到支持的图片(支持格式: {', '.join(SUPPORTED_FORMATS)})")
        return
    
    print(f"找到 {len(files)} 张图片,开始处理...\n")
    success = 0
    
    for i, file in enumerate(files, 1):
        out_path = output_dir / f"{file.stem}.png"
        print(f"[{i}/{len(files)}] {file.name}")
        if remove_white_bg(file, out_path, threshold, soft_range):
            success += 1
    
    print(f"\n完成: {success}/{len(files)} 张成功,输出在 {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="把图片白色背景变透明,保留所有非白内容",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument("input", help="输入文件或文件夹路径")
    parser.add_argument("output", nargs="?", default=None,
                        help="输出路径(可选,默认在原位置加 _out 后缀)")
    parser.add_argument("-t", "--threshold", type=int, default=240,
                        help="白色阈值 0-255,默认 240")
    parser.add_argument("-s", "--soft", type=int, default=10,
                        help="边缘柔化范围,默认 10,设 0 关闭")
    parser.add_argument("--no-soft", action="store_true",
                        help="完全关闭边缘柔化(等同 -s 0)")
    
    args = parser.parse_args()
    
    # 参数校验
    if not (0 <= args.threshold <= 255):
        print(f"错误: threshold 必须在 0-255 之间,当前: {args.threshold}")
        sys.exit(1)
    
    soft_range = 0 if args.no_soft else max(0, args.soft)
    input_path = Path(args.input)
    
    if not input_path.exists():
        print(f"错误: {input_path} 不存在")
        sys.exit(1)
    
    # 分发到单图或批量处理
    if input_path.is_dir():
        output_dir = Path(args.output) if args.output else input_path.parent / f"{input_path.name}_out"
        process_folder(input_path, output_dir, args.threshold, soft_range)
    else:
        if input_path.suffix.lower() not in SUPPORTED_FORMATS:
            print(f"错误: 不支持的格式 {input_path.suffix}")
            print(f"支持的格式: {', '.join(SUPPORTED_FORMATS)}")
            sys.exit(1)
        
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = input_path.parent / f"{input_path.stem}_out.png"
        
        print(f"处理: {input_path.name}")
        if remove_white_bg(input_path, output_path, args.threshold, soft_range):
            print(f"完成: {output_path}")


if __name__ == "__main__":
    main()