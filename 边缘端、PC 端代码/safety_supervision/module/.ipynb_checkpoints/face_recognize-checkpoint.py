from lib.faceDetect import NLFaceDetect
import ctypes

class Face_process:
    def __init__(self):
        self.face_libNamePath = '/usr/local/lib/libNL_faceEnc.so'
        self.nlFaceDetect = NLFaceDetect(self.face_libNamePath)
        self.modelPath = b"/usr/local/lib/rk3399_AI_model"
        self.nlFaceDetect.NL_FD_ComInit(self.modelPath)
        self.fts_list = None  
        self.result_state = False 

    def face_feature(self, image):
        # 人脸检测 → 选最大人脸 → 对齐 → 提取特征
        # 原SDK初始化调用
        try:
            ret = self.nlFaceDetect.NL_FD_InitVarIn(image) #加载采集到的图片，返回0说明成功
            face_num = self.nlFaceDetect.NL_FD_Process_C() #调用人脸检测处理图像，并返回检测的值
            print('人脸个数：', face_num)
            if face_num > 0:
                face_areas = []
                # 原循环逻辑不变
                for i in range(self.nlFaceDetect.djEDVarOut.num):
                    outObject = self.nlFaceDetect.djEDVarOut.faceInfos[i].bbox
                    face_area = (outObject.x2 - outObject.x1) * (outObject.y2 - outObject.y1)
                    face_areas.append(face_area)
                if face_areas:
                    face_area_max = max(face_areas)
                    max_index = face_areas.index(face_area_max)
                    face_info = self.nlFaceDetect.djEDVarOut.faceInfos[max_index]
                    # 对齐调用
                    status = self.nlFaceDetect.NL_EA_Process_C_2(face_info)
                    print('人脸对齐个数：', status)
                    if status > 0:
                        faceNum, faceInfos = self.nlFaceDetect.NL_ER_Process_C()
                        if faceInfos != 0:
                            fts = faceInfos.features[0]
                            self.fts_list = [ft for ft in fts]
                            print("人脸特征提取完成")
                return self.fts_list
            else:
                print('没有检测到人脸')
                return None
        except Exception as e:
            print('error' + str(e))
        
    def get_simil(self, image, sql_data):#sql_data是从数据库中提取的用户信息
        # 读取数据库 → 比对特征 → 输出相似度
        try:
            ret = self.nlFaceDetect.NL_FD_InitVarIn(image)
            face_num = self.nlFaceDetect.NL_FD_Process_C()
            print('人脸个数：', face_num)
            feature_p = ctypes.c_float * 512  # 原C语言512维特征数组定义
            self.result_state = False  # 匹配状态初始化
            status = self.nlFaceDetect.NL_EA_Process_C()
            if status > 0:
                faceNum, faceInfos = self.nlFaceDetect.NL_ER_Process_C()#特征提取模块
                if faceInfos != 0:
                    ft = faceInfos.features[0]  # 实时人脸特征数据
                    if sql_data:#调用数据库中所有的人脸信息
                        for user in sql_data:
                            sql_user_feature = user[3]  # 获取数据库中人脸特征字段
                            sql_user_feature = list(eval(sql_user_feature))  # 字符串转列表
                            feature_ins = feature_p()  # 实例化C数组
                            for i in range(len(sql_user_feature)):
                                feature_ins[i] = sql_user_feature[i]#将每个特征值写入C数组
                            # 相似度比对调用
                            face_simil = self.nlFaceDetect.NL_EC_Process_C(ft, feature_ins)
                            print('人脸相似度：' + str(face_simil))
                            return face_simil
        except Exception as e:
            print('error' + str(e))
    
                        
    def release(self):
        # SDK资源释放调用
        self.nlFaceDetect.NL_FD_Exit()
        print("SDK资源已释放")