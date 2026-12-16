import time   # 时间库
import cv2      # 引入opencv图像处理库
import threading   # 这是python的标准库，线程库
import ipywidgets as widgets    # jupyter画图库
from IPython.display import display  # jupyter显示库
from lib.posePoint import NLPose, gColors, gPosePairs # 引入骨骼秒点算法库

class Bone_detection(threading.Thread):
    def __init__(self):
        super().__init__()
        self.camera_img = None  # 存储待处理的原始图像
        self.processed_img = None
        self.isInit = False
        self.working = False
        self.libNamePath = "/usr/local/lib/libNL_ACTIONENC.so"  # 指定库文件路径
        self.configPath = b"/usr/local/lib/rk3399_AI_model"  # 指定模型以及配置文件路径
        self.lock = threading.Lock()
        
    def pose_init(self):
        if not self.isInit:
            try:
                self.nlPose = NLPose(self.libNamePath)
                if self.nlPose == -1001:
                    print('NL_Pose Error code:', self.nlPose)
                    return False
                
                ret = self.nlPose.NL_Pose_ComInit(self.configPath)
                if ret != 0:
                    print('ComInit Error code:', ret)
                    return False
                
                self.isInit = True
                return True
            except Exception as e:
                print(f"模型初始化失败：{e}")
                return False
    def set_img(self, img):
        with self.lock:
            self.camera_img = img.copy()  # 拷贝避免原图被篡改

    def get_processed_img(self):
        with self.lock:
            # 返回拷贝，避免外部修改影响线程内数据
            return self.processed_img.copy() if self.processed_img is not None else None
        
    def run(self):
        if not self.pose_init():
            self.working = False
            return
        self.working = True
        lineType = 8
        threshold = 0.05
        while self.working:
            try:
                with self.lock:
                    img = self.camera_img
                if not (img is None):
                    height = img.shape[0]
                    width = img.shape[1]
                    if height != 960 or width != 1280:
                        img = cv2.resize(img, (1280, 960), interpolation=cv2.INTER_CUBIC)
                    ret1 = self.nlPose.NL_Pose_InitVarIn(img)
                    if ret1 == 0:
                        person_num = self.nlPose.NL_Pose_Process_C()  # 返回值是目标个数
                        if person_num > 0:
                            # 人体骨骼点结果输出
                            for i in range(int(self.nlPose.djACTVarOut.dwPersonNum)):
                                djActionInfors = self.nlPose.djACTVarOut.pdjActionInfors[i]  # 获取人体信息
                                # 绘制关节点
                                for pose in range(djActionInfors.dwPoseNum):   # 循环关节点的数量
                                    djfPosePos = djActionInfors.fPosePos[pose]   # 获取关节点的信息
                                    if djfPosePos.p_score > 0.05:   # 判断关节点位置坐标的置信度，取大于0.05的值
                                        colorIndex = pose * 3
                                        centerPoint = (int(djfPosePos.x), int(djfPosePos.y))  # 关节点坐标
                                        color = (
                                        gColors[colorIndex + 2], gColors[colorIndex + 1],
                                        gColors[colorIndex])
                                        cv2.circle(img, centerPoint, 3, color, 1, lineType)
                                # 绘制关节点连线
                                for pair in range(0, len(gPosePairs), 2):   # 依据设定好的关键点连线，循环每条线
                                    fPosePos1 = djActionInfors.fPosePos[gPosePairs[pair]]
                                    fPosePos2 = djActionInfors.fPosePos[gPosePairs[pair + 1]]
                                    if (fPosePos1.p_score > threshold) and (fPosePos2.p_score > threshold):
                                        colorIndex = gPosePairs[pair + 1] * 3
                                        color = (gColors[colorIndex + 2],
                                                 gColors[colorIndex + 1],
                                                 gColors[colorIndex])

                                        keypoint1 = (int(fPosePos1.x), int(fPosePos1.y))
                                        keypoint2 = (int(fPosePos2.x), int(fPosePos2.y))
                                        cv2.line(img, keypoint1, keypoint2, color, 5, lineType)

                                # 绘制上半身矩形框
                                RectPoint1 = (self.nlPose.djACTVarOut.pdjUpBodyPos[i].x, 
                                              self.nlPose.djACTVarOut.pdjUpBodyPos[i].y)
                                RectPoint2 = (self.nlPose.djACTVarOut.pdjUpBodyPos[i].x + self.nlPose.djACTVarOut.pdjUpBodyPos[i].width,
                                              self.nlPose.djACTVarOut.pdjUpBodyPos[i].y + self.nlPose.djACTVarOut.pdjUpBodyPos[i].height)
                                cv2.rectangle(img, RectPoint1, RectPoint2, (200, 0, 125), 5, 8)
                with self.lock:
                    self.processed_img = img
                time.sleep(0.01)
            except Exception as e:
                print(f"骨骼检测线程异常：{e}")
                # 异常时短暂休眠，避免无限报错占用资源
                time.sleep(0.01)
            
    def stop(self):
        self.working = False
        # 等待线程循环退出（可选，确保资源释放完成）
        time.sleep(0.1)
        # 释放模型资源（加异常捕获）
        if self.isInit:
            try:
                self.nlPose.NL_Pose_Exit()
                self.isInit = False
                print("模型资源已释放")
            except Exception as e:
                print(f"释放模型资源失败：{e}")