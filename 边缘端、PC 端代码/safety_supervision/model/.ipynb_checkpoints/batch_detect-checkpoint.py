# -*- coding: utf-8 -*-
"""
批量火焰检测脚本
功能：循环遍历文件夹内所有图片，统计火焰检测概率
依赖：model_use_v1.py
"""

import os
import sys
from model_use_v1 import ImageProcessor, ModelInitializer, ImageInferrer, has_fire

IMG_FOLDER = '../img/fire_smoke'
SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp']
MODEL_PATH = './best2.rknn'

def get_image_files(folder_path):
    image_files = []
    if not os.path.exists(folder_path):
        print(u"错误：文件夹不存在 - %s" % folder_path)
        return image_files
    
    for filename in os.listdir(folder_path):
        ext = os.path.splitext(filename)[1].lower()
        if ext in SUPPORTED_FORMATS:
            image_files.append(os.path.join(folder_path, filename))
    
    return sorted(image_files)

def batch_detect(folder_path, model_path='./best.rknn'):
    image_files = get_image_files(folder_path)
    
    if not image_files:
        print(u"未找到任何图片文件！")
        return None
    
    print(u"找到 %d 张图片" % len(image_files))
    print("=" * 60)
    
    processor = ImageProcessor()
    initializer = ModelInitializer(model_path=model_path)
    inferrer = ImageInferrer()
    
    try:
        print("启动图片处理线程...")
        processor.start()
        
        print("启动模型初始化线程...")
        initializer.start()
        initializer.init_model()
        
        if not initializer.wait_ready(timeout=30.0):
            print("模型初始化失败！")
            return None
        
        print("启动推理线程...")
        inferrer.start()
        inferrer.set_rknn(initializer.get_rknn())
        
        print("=" * 60)
        print("开始批量检测...")        
        print("=" * 60) 
        
        total = len(image_files)
        fire_count = 0
        failed_count = 0
        
        for i, img_path in enumerate(image_files, 1):
            filename = os.path.basename(img_path)
            sys.stdout.write("[%d/%d] 检测：%s ... " % (i, total, filename))
            sys.stdout.flush()
            
            processor.add_image(img_path)
            processed = processor.get_result(timeout=5.0)
            
            if processed is None:
                print("处理失败")
                failed_count += 1
                continue
            
            inferrer.add_task(processed)
            result = inferrer.get_result(timeout=10.0)
            
            if result is None or 'error' in result:
                print("推理失败")
                failed_count += 1
                continue
            
            if result.get('has_fire'):
                fire_count += 1
                print("[火焰] (%d个目标)" % len(result.get('results', [])))
            else:
                print("[无火焰]")
        
        valid = total - failed_count
        if valid > 0:
            fire_rate = fire_count / float(valid) * 100
            print("")
            print("=" * 60)
            print("检测结果统计")
            print("=" * 60)
            print("总图片数：%d" % total)
            print("检测失败：%d" % failed_count)
            print("有效检测：%d" % valid)
            print("火焰图片：%d 张" % fire_count)
            print("火焰检测概率：%.2f%%" % fire_rate)
            print("=" * 60)
            
            if fire_rate > 50:
                print("警告：超过一半的图片检测到火焰！")
            elif fire_rate > 20:
                print("注意：检测到较多火焰图片！")
            elif fire_rate > 0:
                print("检测到少量火焰图片")
            else:
                print("未检测到火焰，安全")
        else:
            print("没有有效检测结果")   
            fire_rate = 0
        
        return {'total': total, 'failed': failed_count, 'fire_count': fire_count, 'fire_rate': fire_rate}
    
    finally:
        print("停止线程...")
        inferrer.stop()
        processor.stop()
        print("程序结束")

if __name__ == '__main__':
    print("批量火焰检测系统")
    print("=" * 60) 
    print("图片文件夹：%s" % IMG_FOLDER)
    print("模型路径：%s" % MODEL_PATH)
    print("=" * 60)
    print("")  
    
    batch_detect(IMG_FOLDER, MODEL_PATH)