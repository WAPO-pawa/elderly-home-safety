"""
YOLOv5 RKNN 模型推理工具
专为 RK3588 NPU 优化 - 运行 best_npu.rknn 模型

模型配置:
- 类别：3 类 (fire, smoke, fall)
- 输入尺寸：320x320
- 输出：6 个原始特征图分支

使用说明:
1. 将 best_npu.rknn 放在当前文件夹
2. 准备测试图片
3. 运行：python rknn_inference.py
4. 查看检测结果
"""

import cv2
import numpy as np
from rknn.api import RKNN
import os

# ================= 配置区域 =================

# RKNN 模型路径
RKNN_MODEL = 'best_npu.rknn'

# 类别名称
CLASSES = ['fire', 'smoke', 'fall']

# 输入尺寸
INPUT_SIZE = 320

# 置信度阈值
CONF_THRESH = 0.4

# NMS 阈值
NMS_THRESH = 0.45

# ================= 后处理函数 =================

def letterbox(img, new_shape=(320, 320), color=(114, 114, 114)):
    """
    图像预处理：调整尺寸并填充
    """
    shape = img.shape[:2]
    r = min(new_shape[0]/shape[0], new_shape[1]/shape[1])
    new_unpad = int(round(shape[1]*r)), int(round(shape[0]*r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)

def postprocess(outputs, img_shape, input_shape, conf_thresh=0.4, nms_thresh=0.45):
    """
    YOLOv5 后处理
    处理 6 个原始特征图分支：3 个 bbox + 3 个 score
    """
    # 提取输出
    bbox_outputs = outputs[::2]  # 0, 2, 4 -> bbox 分支
    score_outputs = outputs[1::2]  # 1, 3, 5 -> score 分支
    
    # 检测结果列表
    detections = []
    
    # 遍历每个检测层
    for i in range(len(bbox_outputs)):
        bbox = bbox_outputs[i]
        score = score_outputs[i]
        
        # 获取特征图尺寸
        batch, channel, height, width = bbox.shape
        
        # 计算步长
        stride = INPUT_SIZE / height
        
        # 生成锚点
        anchors = [[10, 13], [16, 30], [33, 23], [30, 61], [62, 45], [59, 119], [116, 90], [156, 198], [373, 326]]
        anchor_idxs = [0, 1, 2] if i == 0 else [3, 4, 5] if i == 1 else [6, 7, 8]
        
        # 处理每个锚点
        for anchor_idx in anchor_idxs:
            anchor = anchors[anchor_idx]
            
            # 遍历特征图
            for y in range(height):
                for x in range(width):
                    # 获取 bbox 和 score
                    bbox_data = bbox[0, :, y, x]
                    score_data = score[0, :, y, x]
                    
                    # 计算置信度
                    max_score = np.max(score_data[4:])
                    if max_score < conf_thresh:
                        continue
                    
                    # 获取类别
                    cls_id = np.argmax(score_data[4:])
                    
                    # 计算 bbox
                    center_x = (x + bbox_data[0]) * stride
                    center_y = (y + bbox_data[1]) * stride
                    w = np.exp(bbox_data[2]) * anchor[0]
                    h = np.exp(bbox_data[3]) * anchor[1]
                    
                    # 转换为左上角和右下角坐标
                    x1 = center_x - w / 2
                    y1 = center_y - h / 2
                    x2 = center_x + w / 2
                    y2 = center_y + h / 2
                    
                    # 添加到检测结果
                    detections.append([x1, y1, x2, y2, max_score, cls_id])
    
    # 转换为 numpy 数组
    detections = np.array(detections)
    
    if len(detections) == 0:
        return []
    
    # NMS 非极大值抑制
    indices = cv2.dnn.NMSBoxes(detections[:, :4], detections[:, 4], conf_thresh, nms_thresh)
    
    if len(indices) == 0:
        return []
    
    # 过滤检测结果
    filtered_detections = detections[indices.flatten()]
    
    # 调整坐标到原始图像尺寸
    r = min(img_shape[0]/input_shape[0], img_shape[1]/input_shape[1])
    dw, dh = (input_shape[1] - img_shape[1]*r)/2, (input_shape[0] - img_shape[0]*r)/2
    
    results = []
    for det in filtered_detections:
        x1, y1, x2, y2, conf, cls_id = det
        
        # 调整坐标
        x1 = (x1 - dw) / r
        y1 = (y1 - dh) / r
        x2 = (x2 - dw) / r
        y2 = (y2 - dh) / r
        
        # 确保坐标在图像范围内
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(img_shape[1], int(x2))
        y2 = min(img_shape[0], int(y2))
        
        results.append({
            'bbox': [x1, y1, x2, y2],
            'confidence': float(conf),
            'class_id': int(cls_id),
            'class_name': CLASSES[int(cls_id)]
        })
    
    return results

def draw_detections(img, detections):
    """
    绘制检测结果
    """
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        conf = det['confidence']
        cls_name = det['class_name']
        
        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 绘制标签
        label = f'{cls_name}: {conf:.2f}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return img

# ================= 主函数 =================

def main():
    print("\n" + "="*60)
    print("YOLOv5 RKNN 模型推理工具")
    print("类别：fire, smoke, fall | 输入：320x320")
    print("="*60)
    
    # 检查模型文件
    if not os.path.exists(RKNN_MODEL):
        print(f"\n❌ 模型文件不存在：{RKNN_MODEL}")
        print(f"请将 best_npu.rknn 放在当前文件夹后重新运行")
        return
    
    print(f"\n模型路径：{RKNN_MODEL}")
    print(f"输入尺寸：{INPUT_SIZE}x{INPUT_SIZE}")
    print(f"置信度阈值：{CONF_THRESH}")
    print(f"NMS 阈值：{NMS_THRESH}")
    
    # 步骤 1: 初始化 RKNN
    print(f"\n[步骤 1/4] 初始化 RKNN...")
    rknn = RKNN(verbose=True)
    print("✓ RKNN 初始化完成")
    
    # 步骤 2: 加载 RKNN 模型
    print(f"\n[步骤 2/4] 加载 RKNN 模型...")
    ret = rknn.load_rknn(RKNN_MODEL)
    if ret != 0:
        print(f"❌ 加载 RKNN 模型失败")
        return
    print("✓ RKNN 模型加载成功")
    
    # 步骤 3: 初始化运行时环境
    print(f"\n[步骤 3/4] 初始化运行时环境...")
    ret = rknn.init_runtime(target='rk3588')
    if ret != 0:
        print(f"❌ 初始化运行时环境失败")
        return
    print("✓ 运行时环境初始化完成")
    
    # 步骤 4: 推理测试
    print(f"\n[步骤 4/4] 推理测试...")
    
    # 测试图片路径
    test_images = [
        'testimg/01.jpg',
        'testimg/02.jpg',
        'testimg/03.jpg'
    ]
    
    # 遍历测试图片
    for img_path in test_images:
        if not os.path.exists(img_path):
            print(f"⚠️  测试图片不存在：{img_path}")
            continue
        
        print(f"\n处理图片：{img_path}")
        
        # 读取图片
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️  无法读取图片：{img_path}")
            continue
        
        # 保存原始图像尺寸
        img_shape = img.shape[:2]
        
        # 预处理
        img_resized, r, (dw, dh) = letterbox(img, (INPUT_SIZE, INPUT_SIZE))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_input = np.transpose(img_rgb, (2, 0, 1))  # HWC -> CHW
        img_input = np.expand_dims(img_input, axis=0)  # 添加 batch 维度
        img_input = img_input.astype(np.float32) / 255.0  # 归一化
        
        # 推理
        outputs = rknn.inference(inputs=[img_input])
        
        # 后处理
        detections = postprocess(outputs, img_shape, (INPUT_SIZE, INPUT_SIZE), CONF_THRESH, NMS_THRESH)
        
        # 绘制结果
        img_with_detections = draw_detections(img.copy(), detections)
        
        # 显示结果
        cv2.imshow('YOLOv5 RKNN Detection', img_with_detections)
        
        # 保存结果
        output_path = f'output_{os.path.basename(img_path)}'
        cv2.imwrite(output_path, img_with_detections)
        print(f"✓ 检测结果已保存：{output_path}")
        
        # 打印检测结果
        print(f"检测到 {len(detections)} 个目标：")
        for i, det in enumerate(detections):
            print(f"  [{i+1}] {det['class_name']}: {det['confidence']:.2f} at {det['bbox']}")
        
        # 等待按键
        if cv2.waitKey(0) == 27:  # ESC 键退出
            break
    
    # 释放资源
    rknn.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("✅ YOLOv5 RKNN 推理完成！")
    print("="*60)

if __name__ == '__main__':
    main()
