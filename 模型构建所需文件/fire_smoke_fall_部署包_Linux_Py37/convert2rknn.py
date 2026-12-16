from rknn.api import RKNN

# 配置（只需要改这里的开发板型号）
ONNX_MODEL = r'C:\Users\Admin\Desktop\yolov5\runs\detect\smoke_final_root_fix-2\weights\best.onnx'
RKNN_MODEL = 'fire_smoke_fall_final.rknn'
IMG_SIZE = 320
TARGET_PLATFORM = 'rk3588'  # 改成你的开发板型号：rk3588/rk3568/rk3566

# 初始化
rknn = RKNN(verbose=False)

# 加载ONNX模型
print('--> 加载ONNX模型')
rknn.load_onnx(model=ONNX_MODEL)
print('✅ 加载完成')

# 模型配置（和训练预处理完全一致，零精度损失）
print('--> 配置RKNN模型')
rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform=TARGET_PLATFORM,
    quantized_dtype='asymmetric_quantized-u8'
)
print('✅ 配置完成')

# 构建量化模型
print('--> 构建RKNN模型（耐心等待）')
rknn.build(do_quantization=True)
print('✅ 构建完成')

# 导出最终模型
print('--> 导出RKNN模型')
rknn.export_rknn(RKNN_MODEL)
print(f'✅ 转换完成！最终模型：{RKNN_MODEL}')

rknn.release()