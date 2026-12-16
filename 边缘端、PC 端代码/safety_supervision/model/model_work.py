# -*- coding: utf-8 -*-
import sys
sys.path.append("/usr/local/lib/python3.7/dist-packages")

import cv2
import numpy as np
import os
from rknn.api import RKNN

# ================= Core Config =================
MODEL_PATH = "best_npu.rknn"
INPUT_SIZE = 320
CLASS_NAMES = ["fire", "smoke", "fall"]
CONF_THRESHOLD = 0.3  
NMS_THRESHOLD = 0.5
OUTPUT_DIR = "final_results_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# YOLOv5 Parameters for 320x320
STRIDES = [8, 16, 32]
ANCHORS = np.array([
    [[10,13], [16,30], [33,23]],
    [[30,61], [62,45], [59,119]],
    [[116,90], [156,198], [373,326]]
], dtype=np.float32)
REG_MAX = 16

# 基础激活函数
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

# 图像预处理
def preprocess(img):
    h0, w0 = img.shape[:2]
    scale = min(INPUT_SIZE / h0, INPUT_SIZE / w0)
    new_h, new_w = int(h0 * scale), int(w0 * scale)
    
    # Letterbox padding
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h = (INPUT_SIZE - new_h) / 2
    pad_w = (INPUT_SIZE - new_w) / 2
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    
    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    
    # BGR to RGB, NO division by 255!
    img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
    input_tensor = np.expand_dims(img_rgb, axis=0)
    
    return input_tensor, (scale, left, top, new_w, new_h)

# 模型解码
def decode_outputs_optimized(outputs):
    """Optimized decoder with correct anchor handling"""
    all_boxes = []
    all_scores = []
    
    for i in range(3):
        # Get features
        bbox_feat = np.array(outputs[i*2]).squeeze()  # (64, h, w)
        cls_feat = np.array(outputs[i*2+1]).squeeze()  # (3, h, w)
        
        h, w = bbox_feat.shape[1], bbox_feat.shape[2]
        stride = STRIDES[i]
        anchors = ANCHORS[i]
        
        # Transpose to (h, w, c)
        bbox_feat = bbox_feat.transpose(1, 2, 0)  # (h, w, 64)
        cls_feat = cls_feat.transpose(1, 2, 0)    # (h, w, 3)
        
        # DFL decode for bbox
        bbox_feat = bbox_feat.reshape(h, w, 4, REG_MAX)
        bbox_feat = softmax(bbox_feat, axis=-1)
        dfl_coords = np.arange(REG_MAX, dtype=np.float32)
        bbox_pred = np.sum(bbox_feat * dfl_coords, axis=-1)  # (h, w, 4)
        
        # Generate grid
        grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        grid = np.stack([grid_x, grid_y], axis=-1).astype(np.float32)  # (h, w, 2)
        
        # Process each anchor
        for a_idx in range(3):
            anchor = anchors[a_idx]
            
            # Decode xywh
            pred_xy = bbox_pred[..., :2]
            pred_wh = bbox_pred[..., 2:]
            
            xy = (sigmoid(pred_xy) * 2 - 0.5 + grid) * stride
            wh = (sigmoid(pred_wh) * 2) ** 2 * anchor
            
            # Convert to x1y1x2y2
            x1y1 = xy - wh / 2
            x2y2 = xy + wh / 2
            boxes = np.concatenate([x1y1, x2y2], axis=-1).reshape(-1, 4)
            
            # Decode scores
            scores = sigmoid(cls_feat).reshape(-1, 3)
            
            all_boxes.append(boxes)
            all_scores.append(scores)
    
    return np.concatenate(all_boxes, axis=0), np.concatenate(all_scores, axis=0)

# 非极大值抑制函数
def nms(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return []
    
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep

# 检测结果绘制
def draw_detections(img, boxes, scores, class_ids):
    colors = [(0,0,255), (0,165,255), (0,255,0)]  # fire(red), smoke(orange), fall(green)
    
    for box, score, cls_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box.astype(int)
        cls_name = CLASS_NAMES[cls_id]
        color = colors[cls_id]
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name}: {score:.2f}"
        (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(img, (x1, y1 - h - baseline), (x1 + w, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
    
    return img

def main():
    # 初始化
    rknn = RKNN()
    print(f"Loading model: {MODEL_PATH}")
    
    if rknn.load_rknn(MODEL_PATH) != 0:
        print("Load model failed!")
        return
    
    if rknn.init_runtime() != 0:
        print("Init runtime failed!")
        return
    print("Model ready!\n")
    
    # 测试图片引入
    image_files = ["./testimg/01.jpg", "./testimg/02.jpg", "./testimg/03.jpg"]
    
    for img_file in image_files:
        if not os.path.exists(img_file):
            print(f"Skip: {img_file} not found")
            continue
        
        print(f"\nProcessing: {img_file}")
        img = cv2.imread(img_file)
        if img is None:
            continue
        
        # 图片预处理
        input_tensor, (scale, pad_left, pad_top, new_w, new_h) = preprocess(img)
        
        # 模型推理
        outputs = rknn.inference(inputs=[input_tensor])
        
        # 解码输出
        boxes, scores = decode_outputs_optimized(outputs)
        
        if len(boxes) == 0:
            print("  No objects detected")
        else:
            # 置信度过滤（低于0.3的框丢弃）
            max_scores = np.max(scores, axis=1)
            class_ids = np.argmax(scores, axis=1)
            
            # Filter by confidence
            mask = max_scores >= CONF_THRESHOLD
            boxes = boxes[mask]
            max_scores = max_scores[mask]
            class_ids = class_ids[mask] #过滤后结果
            
            print(f"  Detected {len(boxes)} objects before NMS")
            
            if len(boxes) > 0:
                # NMS
                keep = nms(boxes, max_scores, NMS_THRESHOLD)
                boxes = boxes[keep]
                max_scores = max_scores[keep]
                class_ids = class_ids[keep]
                
                print(f"  Detected {len(boxes)} objects after NMS")
                
                # Scale back to original image (FIXED!)
                # First scale back to letterbox size
                boxes[:, 0] = boxes[:, 0]
                boxes[:, 1] = boxes[:, 1]
                boxes[:, 2] = boxes[:, 2]
                boxes[:, 3] = boxes[:, 3]
                
                # Then subtract padding and scale to original
                boxes[:, 0] = (boxes[:, 0] - pad_left) / scale
                boxes[:, 1] = (boxes[:, 1] - pad_top) / scale
                boxes[:, 2] = (boxes[:, 2] - pad_left) / scale
                boxes[:, 3] = (boxes[:, 3] - pad_top) / scale
                
                # Clip to image bounds
                h0, w0 = img.shape[:2]
                boxes[:, 0] = np.clip(boxes[:, 0], 0, w0)
                boxes[:, 1] = np.clip(boxes[:, 1], 0, h0)
                boxes[:, 2] = np.clip(boxes[:, 2], 0, w0)
                boxes[:, 3] = np.clip(boxes[:, 3], 0, h0)
                
                # Filter out boxes that are too large (e.g. full image)
                valid_boxes = []
                valid_scores = []
                valid_class_ids = []
                for box, score, cls_id in zip(boxes, max_scores, class_ids):
                    x1, y1, x2, y2 = box
                    box_w = x2 - x1
                    box_h = y2 - y1
                    # Skip boxes that are more than 90% of the image
                    if box_w < w0 * 0.9 and box_h < h0 * 0.9:
                        valid_boxes.append(box)
                        valid_scores.append(score)
                        valid_class_ids.append(cls_id)
                
                if len(valid_boxes) > 0:
                    boxes = np.array(valid_boxes)
                    max_scores = np.array(valid_scores)
                    class_ids = np.array(valid_class_ids)
                    
                    # Draw
                    img = draw_detections(img, boxes, max_scores, class_ids)
                    
                    # Print results
                    for box, score, cls_id in zip(boxes, max_scores, class_ids):
                        x1, y1, x2, y2 = box.astype(int)
                        print(f"    - {CLASS_NAMES[cls_id]}: {score:.2f} at ({x1},{y1},{x2},{y2})")
                else:
                    print("  No valid objects after filtering")
        
        # Save result
        output_path = os.path.join(OUTPUT_DIR, f"result_{img_file}")
        cv2.imwrite(output_path, img)
        print(f"  Saved result: {output_path}")
    
    # Release
    rknn.release()
    print("\nAll done! Results saved to:", os.path.abspath(OUTPUT_DIR))

if __name__ == "__main__":
    main()