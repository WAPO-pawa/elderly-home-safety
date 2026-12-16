import cv2
import numpy as np
from rknn.api import RKNN

# ==================== 配置参数 ====================
RKNN_MODEL = './best2.rknn'      # RKNN 模型路径
IMG_PATH = '../img/fire_smoke/27.jpg'  # 待检测图片
BOX_THRESH = 0.5                 # 置信度阈值
IMG_SIZE = 640                   # 模型输入尺寸
CLASSES = ('fire', 'smoke', 'fall')  # 类别名称

# ==================== 后处理函数 ====================
def post_process(outputs):
    output = outputs[0]
    output = np.transpose(output, (0, 2, 1))
    return output[0]

def nms_boxes(boxes, scores):
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    
    areas = w * h
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
        
        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1
        
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= 0.6)[0]
        order = order[inds + 1]
    
    return np.array(keep)

def detect_fire(rknn, img_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误：无法读取图片 {img_path}")
        return None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    
    outputs = rknn.inference(inputs=[img_resized])
    detections = post_process(outputs)
    
    boxes = detections[:, :4]
    scores = detections[:, 4]
    class_probs = detections[:, 5:]
    classes = np.argmax(class_probs, axis=1)
    
    pos = np.where(scores >= BOX_THRESH)
    boxes = boxes[pos]
    classes = classes[pos]
    scores = scores[pos]
    
    if len(scores) > 0:
        keep = nms_boxes(boxes, scores)
        boxes = boxes[keep]
        classes = classes[keep]
        scores = scores[keep]
    
    results = []
    for i in range(len(boxes)):
        result = {
            'class': CLASSES[classes[i]],
            'score': float(scores[i]),
            'box': boxes[i].tolist()
        }
        results.append(result)
    
    return results

if __name__ == '__main__':
    rknn = RKNN(verbose=False)
    
    try:
        print(f'加载模型：{RKNN_MODEL}')
        ret = rknn.load_rknn(RKNN_MODEL)
        if ret != 0:
            print(f'加载模型失败！错误码：{ret}')
            exit(1)
        
        print('初始化 NPU 环境...')
        ret = rknn.init_runtime()
        if ret != 0:
            print(f'初始化环境失败！错误码：{ret}')
            exit(1)
        
        print('模型加载完成\n')
        
        print(f'检测图片：{IMG_PATH}')
        results = detect_fire(rknn, IMG_PATH)
        
        if results:
            print(f'\n检测到 {len(results)} 个目标：')
            print('-' * 50)
            for i, result in enumerate(results, 1):
                print(f"[{i}] 类别：{result['class']}")
                print(f"    置信度：{result['score']:.4f}")
                print(f"    坐标：{result['box']}")
                print()
            
            fire_detected = any(r['class'] == 'fire' for r in results)
            if fire_detected:
                print('警告：检测到火焰！')
            else:
                print('未检测到火焰')
        else:
            print('\n 未检测到任何目标')
    
    except Exception as e:
        print(f'\n 发生错误：{e}')
    
    finally:
        rknn.release()
        print('\n程序结束')
