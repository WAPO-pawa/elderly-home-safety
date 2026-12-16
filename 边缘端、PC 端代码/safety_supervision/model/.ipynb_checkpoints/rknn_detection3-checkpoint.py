# -*- coding: utf-8 -*-
import sys
sys.path.append("/usr/local/lib/python3.7/dist-packages")

import cv2
import numpy as np
import os
from rknn.api import RKNN
from typing import Tuple, List, Dict, Optional

# ================= 全局配置（保持原逻辑不变） =================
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

# ================= 模型管理类（简化冗余打印） =================
class RKNNInferenceModel:
    """RKNN模型管理类：负责模型加载、初始化、推理及置信度计算"""
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.rknn: Optional[RKNN] = None
        self.is_initialized = False
    
    def load_and_init_model(self) -> bool:
        """加载并初始化RKNN模型"""
        try:
            self.rknn = RKNN()
            if self.rknn.load_rknn(self.model_path) != 0:
                raise RuntimeError("Load model failed!")
            if self.rknn.init_runtime() != 0:
                raise RuntimeError("Init runtime failed!")
            self.is_initialized = True
            return True
        except Exception as e:
            print(f"[Error] Model init failed: {str(e)}")
            return False
    
    def inference(self, input_tensor: np.ndarray) -> Optional[List[np.ndarray]]:
        """模型推理
        Args:
            input_tensor: 预处理后的输入张量
        Returns:
            模型输出结果列表，失败返回None
        """
        if not self.is_initialized or self.rknn is None:
            print("[Error] Model not initialized!")
            return None
        try:
            outputs = self.rknn.inference(inputs=[input_tensor])
            return outputs
        except Exception as e:
            print(f"[Error] Inference error: {str(e)}")
            return None
    
    def get_max_confidence(self, scores: np.ndarray) -> Tuple[float, int, str]:
        """获取置信度最高值及对应类别（原逻辑完全保留）
        Args:
            scores: 所有检测框的类别得分矩阵 (n, 3)
        Returns:
            (最高置信度(float), 类别ID(int), 类别名称(str))
        """
        if scores.size == 0:
            return 0.0, -1, "none"
        
        max_scores_per_box = np.max(scores, axis=1)
        max_idx = np.argmax(max_scores_per_box)
        max_conf = max_scores_per_box[max_idx]
        class_id = np.argmax(scores[max_idx])
        class_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else "unknown"
        
        return float(max_conf), int(class_id), class_name
    
    def release(self):
        """释放模型资源"""
        if self.rknn is not None:
            self.rknn.release()
            self.is_initialized = False

# ================= 图像处理类（原逻辑完全保留） =================
class ImageProcessor:
    """图像处理类：负责图像预处理、后处理、绘制检测结果"""
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
    
    @staticmethod
    def preprocess(img: np.ndarray) -> Tuple[np.ndarray, Tuple[float, int, int, int, int]]:
        """图像预处理：缩放、填充、格式转换
        Returns:
            (输入张量, (缩放比例, 左填充, 上填充, 新宽度, 新高度))
        """
        h0, w0 = img.shape[:2]
        scale = min(INPUT_SIZE / h0, INPUT_SIZE / w0)
        new_h, new_w = int(h0 * scale), int(w0 * scale)
        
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
        img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
        input_tensor = np.expand_dims(img_rgb, axis=0)
        
        return input_tensor, (scale, left, top, new_w, new_h)
    
    @staticmethod
    def decode_outputs_optimized(outputs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        all_boxes = []
        all_scores = []
        
        for i in range(3):
            bbox_feat = np.array(outputs[i*2]).squeeze()
            cls_feat = np.array(outputs[i*2+1]).squeeze()
            
            h, w = bbox_feat.shape[1], bbox_feat.shape[2]
            stride = STRIDES[i]
            anchors = ANCHORS[i]
            
            bbox_feat = bbox_feat.transpose(1, 2, 0)
            cls_feat = cls_feat.transpose(1, 2, 0)
            
            bbox_feat = bbox_feat.reshape(h, w, 4, REG_MAX)
            bbox_feat = ImageProcessor.softmax(bbox_feat, axis=-1)
            dfl_coords = np.arange(REG_MAX, dtype=np.float32)
            bbox_pred = np.sum(bbox_feat * dfl_coords, axis=-1)
            
            grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
            grid = np.stack([grid_x, grid_y], axis=-1).astype(np.float32)
            
            for a_idx in range(3):
                anchor = anchors[a_idx]
                pred_xy = bbox_pred[..., :2]
                pred_wh = bbox_pred[..., 2:]
                
                xy = (ImageProcessor.sigmoid(pred_xy) * 2 - 0.5 + grid) * stride
                wh = (ImageProcessor.sigmoid(pred_wh) * 2) ** 2 * anchor
                
                x1y1 = xy - wh / 2
                x2y2 = xy + wh / 2
                boxes = np.concatenate([x1y1, x2y2], axis=-1).reshape(-1, 4)
                scores = ImageProcessor.sigmoid(cls_feat).reshape(-1, 3)
                
                all_boxes.append(boxes)
                all_scores.append(scores)
        
        return np.concatenate(all_boxes, axis=0), np.concatenate(all_scores, axis=0)
    
    @staticmethod
    def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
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
    
    @staticmethod
    def restore_boxes_to_original(
        boxes: np.ndarray, 
        scale: float, 
        pad_left: int, 
        pad_top: int, 
        img_h: int, 
        img_w: int
    ) -> np.ndarray:
        boxes[:, 0] = (boxes[:, 0] - pad_left) / scale
        boxes[:, 1] = (boxes[:, 1] - pad_top) / scale
        boxes[:, 2] = (boxes[:, 2] - pad_left) / scale
        boxes[:, 3] = (boxes[:, 3] - pad_top) / scale
        
        boxes[:, 0] = np.clip(boxes[:, 0], 0, img_w)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, img_h)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, img_w)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, img_h)
        
        return boxes
    
    @staticmethod
    def filter_valid_boxes(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, img_h: int, img_w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid_boxes = []
        valid_scores = []
        valid_class_ids = []
        
        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < img_w * 0.9 and box_h < img_h * 0.9:
                valid_boxes.append(box)
                valid_scores.append(score)
                valid_class_ids.append(cls_id)
        
        return (
            np.array(valid_boxes) if valid_boxes else np.array([]),
            np.array(valid_scores) if valid_scores else np.array([]),
            np.array(valid_class_ids) if valid_class_ids else np.array([])
        )
    
    @staticmethod
    def draw_detections(img: np.ndarray, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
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

# ================= 核心帧处理函数（适配视频流输入） =================
def process_video_frame(model: RKNNInferenceModel, processor: ImageProcessor, frame: np.ndarray, save_result: bool = False, frame_name: str = "frame.jpg") -> Dict:
    """
    处理单张视频帧（核心函数，替代原线程类）
    Args:
        model: 初始化后的RKNN模型实例
        processor: 图像处理实例
        frame: 视频帧（np.ndarray，BGR格式）
        save_result: 是否保存绘制后的帧
        frame_name: 保存帧的名称（仅save_result=True时生效）
    Returns:
        处理结果字典，包含最高置信度、检测框等信息
    """
    result = {"status": "success", "max_conf": 0.0, "max_conf_int": 0, "max_class": "none", "detections": []}
    try:
        img_h, img_w = frame.shape[:2]
        
        # 1. 预处理
        input_tensor, (scale, pad_left, pad_top, new_w, new_h) = processor.preprocess(frame)
        
        # 2. 模型推理
        outputs = model.inference(input_tensor)
        if outputs is None:
            raise RuntimeError("Inference failed")
        
        # 3. 后处理解码
        boxes, scores = processor.decode_outputs_optimized(outputs)
        
        if len(boxes) > 0:
            # 4. 获取最高置信度（原逻辑）
            max_conf, max_class_id, max_class_name = model.get_max_confidence(scores)
            
            # ==================== 关键标注：int形式最高置信度 ====================
            # 方式1：直接取整（置信度是0-1的浮点数，直接转int会丢失精度，建议用百分比）
            # max_conf_int = int(max_conf)  # 仅当max_conf>=1时有效，不推荐
            # 方式2：转换为百分比后取整（推荐，保留有效信息）
            max_conf_int = int(round(max_conf * 100))  # 例如0.85 → 85，0.3 → 30
            # ====================================================================
            
            result["max_conf"] = max_conf
            result["max_conf_int"] = max_conf_int  # 存入int形式的最高置信度
            result["max_class"] = max_class_name
            
            # 5. 置信度过滤
            max_scores_per_box = np.max(scores, axis=1)
            class_ids = np.argmax(scores, axis=1)
            mask = max_scores_per_box >= CONF_THRESHOLD
            boxes = boxes[mask]
            max_scores_per_box = max_scores_per_box[mask]
            class_ids = class_ids[mask]
            
            if len(boxes) > 0:
                # 6. NMS过滤
                keep = processor.nms(boxes, max_scores_per_box, NMS_THRESHOLD)
                boxes = boxes[keep]
                max_scores_per_box = max_scores_per_box[keep]
                class_ids = class_ids[keep]
                
                # 7. 还原检测框到原图
                boxes = processor.restore_boxes_to_original(boxes, scale, pad_left, pad_top, img_h, img_w)
                
                # 8. 过滤无效框
                boxes, max_scores_per_box, class_ids = processor.filter_valid_boxes(
                    boxes, max_scores_per_box, class_ids, img_h, img_w
                )
                
                # 9. 绘制检测结果
                if len(boxes) > 0:
                    frame = processor.draw_detections(frame, boxes, max_scores_per_box, class_ids)
                    # 记录检测框信息
                    detections = []
                    for box, score, cls_id in zip(boxes, max_scores_per_box, class_ids):
                        x1, y1, x2, y2 = box.astype(int)
                        detections.append({
                            "class": CLASS_NAMES[cls_id],
                            "score": float(score),
                            "bbox": [int(x1), int(y1), int(x2), int(y2)]
                        })
                    result["detections"] = detections
        
        # 保存结果（可选）
        if save_result:
            output_path = os.path.join(OUTPUT_DIR, frame_name)
            cv2.imwrite(output_path, frame)
        
    except Exception as e:
        result["status"] = "failed"
        result["error"] = str(e)
        print(f"[Error] Frame process failed: {str(e)}")
    
    return result

# ================= 示例：视频流处理入口 =================
def main():
    # 1. 初始化模型
    model = RKNNInferenceModel(MODEL_PATH)
    if not model.load_and_init_model():
        sys.exit(1)
    
    # 2. 初始化图像处理工具
    processor = ImageProcessor()
    
    # 3. 模拟视频流帧输入（替换为你的实际视频流帧读取逻辑）
    # 示例1：读取本地视频
    cap = cv2.VideoCapture(0)  # 替换为你的视频路径/摄像头索引（如0）
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 处理单帧
        frame_result = process_video_frame(
            model=model,
            processor=processor,
            frame=frame,
            save_result=True,  # 是否保存检测后的帧
            frame_name=f"frame_{frame_idx}.jpg"
        )
        
        # 打印关键结果（可根据需要删除）
        print(f"Frame {frame_idx} - 最高置信度(int): {frame_result['max_conf_int']}, 类别: {frame_result['max_class']}")
        
        # 显示帧（可选）
        cv2.imshow("Detection Result", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_idx += 1
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    model.release()
    print(f"\nAll done! Results saved to: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()