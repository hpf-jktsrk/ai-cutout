"""
split_objects.py - 按物体自动切分图片(通用版)
"""

import argparse
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from scipy import ndimage

# ============ 默认参数(改这里调) ============
THRESHOLD = 240    # 白底阈值,0-255
MIN_AREA = 100     # 最小区域面积像素
DILATION = 25       # 膨胀像素,越大越合并
PADDING = 10       # 切出图四周留白
ROW_TOLERANCE = 80 # 同行 y 容差(影响排序)
# ============================================

SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'}


def to_alpha_mask(img, threshold=THRESHOLD):
    arr = np.array(img.convert("RGBA"))
    if arr[:, :, 3].min() < 255:
        return arr
    whiteness = arr[:, :, :3].min(axis=2)
    arr[whiteness >= threshold, 3] = 0
    return arr


def sort_regions_by_position(regions, row_tolerance=ROW_TOLERANCE):
    regions.sort(key=lambda r: r['y'])
    rows = []
    for r in regions:
        if rows and abs(r['y'] - rows[-1][0]['y']) < row_tolerance:
            rows[-1].append(r)
        else:
            rows.append([r])
    sorted_regions = []
    for row in rows:
        row.sort(key=lambda r: r['x'])
        sorted_regions.extend(row)
    return sorted_regions


def split_objects(input_path, output_dir,
                  threshold=THRESHOLD, min_area=MIN_AREA,
                  dilation=DILATION, padding=PADDING):
    img = Image.open(input_path)
    arr = to_alpha_mask(img, threshold)
    H, W = arr.shape[:2]
    
    mask = arr[:, :, 3] > 0
    if dilation > 0:
        mask = ndimage.binary_dilation(mask, iterations=dilation)
    
    labeled, num_features = ndimage.label(mask)
    print(f"  检测到 {num_features} 个连通区域")
    
    if num_features == 0:
        print("  没找到任何物体,检查输入图")
        return
    
    bboxes = ndimage.find_objects(labeled)
    valid_regions = []
    for bbox in bboxes:
        if bbox is None:
            continue
        y_slice, x_slice = bbox
        h = y_slice.stop - y_slice.start
        w = x_slice.stop - x_slice.start
        if h * w < min_area:
            continue
        valid_regions.append({
            'bbox': bbox, 'x': x_slice.start, 'y': y_slice.start,
            'w': w, 'h': h,
        })
    
    valid_regions = sort_regions_by_position(valid_regions)
    
    output_dir = Path(output_dir)
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for idx, r in enumerate(valid_regions, start=1):
        y_slice, x_slice = r['bbox']
        y0 = max(0, y_slice.start - padding)
        y1 = min(H, y_slice.stop + padding)
        x0 = max(0, x_slice.start - padding)
        x1 = min(W, x_slice.stop + padding)
        
        cropped = arr[y0:y1, x0:x1].copy()
        out_path = output_dir / f"{idx:03d}.png"
        Image.fromarray(cropped).save(out_path, "PNG")
        print(f"  {out_path.name}: {x1-x0}x{y1-y0}")
    
    print(f"\n完成: 输出 {len(valid_regions)} 个文件到 {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="按物体自动切分图片",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="输入图片(透明 PNG 或白底图)")
    parser.add_argument("output", nargs="?", default=None, help="输出目录(可选)")
    parser.add_argument("-t", "--threshold", type=int, default=THRESHOLD,
                        help=f"白底阈值,默认 {THRESHOLD}")
    parser.add_argument("-m", "--min-area", type=int, default=MIN_AREA,
                        help=f"最小区域面积像素,默认 {MIN_AREA}")
    parser.add_argument("-d", "--dilation", type=int, default=DILATION,
                        help=f"膨胀像素,默认 {DILATION}")
    parser.add_argument("-p", "--padding", type=int, default=PADDING,
                        help=f"切出图四周留白像素,默认 {PADDING}")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: {input_path} 不存在")
        sys.exit(1)
    if input_path.suffix.lower() not in SUPPORTED_FORMATS:
        print(f"错误: 不支持的格式 {input_path.suffix}")
        sys.exit(1)
    
    output_dir = Path(args.output) if args.output else input_path.parent / f"{input_path.stem}_split"
    
    print(f"处理: {input_path.name}")
    split_objects(input_path, output_dir,
                  threshold=args.threshold,
                  min_area=args.min_area,
                  dilation=args.dilation,
                  padding=args.padding)


if __name__ == "__main__":
    main()