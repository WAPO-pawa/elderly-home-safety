# -*- coding: utf-8 -*-
import sys
sys.path.append("/usr/local/lib/python3.7/dist-packages")

import cv2
import numpy as np
import os
import time
from rknn.api import RKNN
from typing import Tuple, List, Dict, Optional

# ================= 全局配置（删除保存相关，调整置信度阈值） =================
MODEL_PATH = "best_npu.rknn"
INPUT_SIZE = 320
CLASS_NAMES = ["fire", "smoke", "fall"]
CONF_THRESHOLD = 0.3  # 原阈值保留，新增过滤输出的阈值0.2
NMS_THRESHOLD = 0.5
DETECTION_INTERVAL = 0.4  # 检测时间间隔0.4秒

# YOLOv5 Parameters for 320x320
STRIDES = [8, 16, 32]
ANCHORS = np.array([
    [[10,13], [16,30], [33,23]],
    [[30,61], [62,45], [59,119]],
    [[116,90], [156,198], [373,326]]
], dtype=np.float32)
REG_MAX = 16

# ================= 模型管理类（调整置信度函数，仅返回float核心值） =================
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
        """获取置信度最高值（float）及对应类别（过滤<0.2的置为0/none）
        Args:
            scores: 所有检测框的类别得分矩阵 (n, 3)
        Returns:
            (最高置信度(float), 类别ID(int), 类别名称(str))
        """
        if scores.size == 0:
            return 0.0, -1, "none"
        
        max_scores_per_box = np.max(scores, axis=1)
        max_idx = np.argmax(max_scores_per_box)
        max_conf = float(max_scores_per_box[max_idx])  # 明确转为float
        class_id = int(np.argmax(scores[max_idx]))
        class_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else "unknown"
        
        # 过滤置信度<0.2的结果
        if max_conf < 0.2:
            return 0.0, -1, "none"
        
        return max_conf, class_id, class_name
    
    def release(self):
        """释放模型资源"""
        if self.rknn is not None:
            self.rknn.release()
            self.is_initialized = False

# ================= 图像处理类（删除画框功能，保留核心预处理/后处理） =================
class ImageProcessor:
    """图像处理类：负责图像预处理、后处理（删除绘制功能）"""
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

# ================= 核心图像处理函数（适配外部输入img） =================
def process_image(model: RKNNInferenceModel, processor: ImageProcessor, img: np.ndarray) -> Dict:
    """
    处理单张输入图像（外部程序调用核心函数）
    Args:
        model: 初始化后的RKNN模型实例
        processor: 图像处理实例
        img: 输入图像（np.ndarray，BGR格式，与cv2.imread/视频帧格式一致）
    Returns:
        处理结果字典：
        {
            "status": "success/failed",
            "max_conf": 最高置信度(float, <0.2时为0.0),
            "class_id": 类别ID(int, <0.2时为-1),
            "class_name": 类别名称(str, <0.2时为"none"),
            "detections": 检测框列表（仅保留置信度≥0.2的）
        }
    """
    result = {
        "status": "success",
        "max_conf": 0.0,
        "class_id": -1,
        "class_name": "none",
        "detections": []
    }
    try:
        img_h, img_w = img.shape[:2]
        
        # 1. 预处理
        input_tensor, (scale, pad_left, pad_top, new_w, new_h) = processor.preprocess(img)
        
        # 2. 模型推理
        outputs = model.inference(input_tensor)
        if outputs is None:
            raise RuntimeError("Inference failed")
        
        # 3. 后处理解码
        boxes, scores = processor.decode_outputs_optimized(outputs)
        
        if len(boxes) > 0:
            # 4. 获取最高置信度（float，过滤<0.2）
            max_conf, class_id, class_name = model.get_max_confidence(scores)
            result["max_conf"] = max_conf
            result["class_id"] = class_id
            result["class_name"] = class_name
            
            # 仅当最高置信度≥0.2时，处理检测框
            if max_conf >= 0.2:
                # 5. 置信度过滤（≥CONF_THRESHOLD）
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
                    
                    # 9. 记录检测框（仅保留≥0.2的）
                    detections = []
                    for box, score, cls_id in zip(boxes, max_scores_per_box, class_ids):
                        if score >= 0.2:
                            x1, y1, x2, y2 = box.astype(int)
                            detections.append({
                                "class": CLASS_NAMES[cls_id],
                                "score": float(score),
                                "bbox": [int(x1), int(y1), int(x2), int(y2)]
                            })
                    result["detections"] = detections
        
    except Exception as e:
        result["status"] = "failed"
        result["error"] = str(e)
        print(f"[Error] Image process failed: {str(e)}")
    
    return result

# ================= 示例：外部程序调用模板（带0.4s时间间隔） =================
def main():
    # 1. 初始化模型（全局仅需初始化一次）
    model = RKNNInferenceModel(MODEL_PATH)
    if not model.load_and_init_model():
        sys.exit(1)
    
    # 2. 初始化图像处理工具（全局仅需初始化一次）
    processor = ImageProcessor()
    
    # 3. 时间间隔控制变量
    last_detection_time = 0.0
    
    # ########## 外部程序输入图像的两种方式 ##########
    # 方式1：从文件读取图像（测试用）
    # img = cv2.imread("your_input_image.jpg")  # 替换为你的图像路径
    
    # 方式2：从视频流帧读取（模拟外部程序截取的帧）
    cap = cv2.VideoCapture(0)  # 替换为你的视频流/摄像头索引
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 检查时间间隔（0.4秒）
        current_time = time.time()
        if current_time - last_detection_time < DETECTION_INTERVAL:
            continue  # 未到间隔，跳过本次检测
        
        # 更新上次检测时间
        last_detection_time = current_time
        
        # 处理当前帧（核心调用）
        result = process_image(model, processor, frame)
        
        # 仅输出置信度≥0.2的信息
        if result["max_conf"] >= 0.2:
            print(f"检测结果 - 置信度: {result['max_conf']:.4f}, 类别: {result['class_name']}, 类别ID: {result['class_id']}")
            # 可选：打印检测框
            # print(f"检测框列表: {result['detections']}")
        
        # 按q退出（可选）
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    model.release()

if __name__ == "__main__":
    main()